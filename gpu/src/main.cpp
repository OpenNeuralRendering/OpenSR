// SPDX-License-Identifier: GPL-3.0-or-later
// osr_run: runs a job script on the GPU (docs/FASE3-K-GPU.md). The Python side (gpu/tools/job.py) builds the
// script; this program only creates buffers, records dispatches and dumps results. One command per line:
//   kernel <name> <spv> [subgroup]          load a pipeline (subgroup: required size, 0 = any)
//   buf <name> <bytes> [file]               host-visible buffer, zero or filled from a file
//   load <name> <file> [offset]             host copy into a buffer now
//   patch <buf> <offset> <src> [add]        write the device address of <src> (+add) at <offset> (host, now)
//   begin                                   start recording
//   dispatch <kernel> <gx> <gy> <gz> <push...>   push tokens: a:<buf>[+off] (8 bytes), n:0 (null pointer), u:<uint>,
//                                                i:<int>, f:<float>
//   barrier | fill <buf> <u32> | copy <dst> <src> | stamp <label>
//   submit                                  run and wait; prints the stamps (ms from the first)
//   dump <buf> <file> [bytes]
#include "vk.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace osr;

static std::vector<char> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    return {std::istreambuf_iterator<char>(f), {}};
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: osr_run <job.txt>\n");
        return 2;
    }
    try {
        Vk vk;
        vk.init();
        std::fprintf(stderr, "device: %s (coopmat %d)\n", vk.name.c_str(), int(vk.coopmat));
        std::map<std::string, Buffer> bufs;
        std::map<std::string, Kernel> kern;
        std::vector<std::string> labels;
        auto B = [&](const std::string& n) -> Buffer& {
            auto it = bufs.find(n);
            if (it == bufs.end()) throw std::runtime_error("no buffer " + n);
            return it->second;
        };
        std::ifstream job(argv[1]);
        if (!job) throw std::runtime_error("cannot open job");
        std::string line;
        int ln = 0;
        while (std::getline(job, line)) {
            ++ln;
            std::istringstream ss(line);
            std::string cmd;
            if (!(ss >> cmd) || cmd[0] == '#') continue;
            if (cmd == "kernel") {
                std::string n, p;
                uint32_t sg = 0;
                ss >> n >> p >> sg;
                kern[n] = vk.load(p, sg);
            } else if (cmd == "buf") {
                std::string n, f;
                uint64_t size;
                ss >> n >> size >> f;
                if (bufs.count(n)) vk.destroy(bufs[n]);
                Buffer b = vk.create(size);
                std::memset(b.map, 0, size);
                if (!f.empty()) {
                    auto d = read_file(f);
                    std::memcpy(b.map, d.data(), std::min<size_t>(d.size(), size));
                }
                bufs[n] = b;
            } else if (cmd == "load") {
                std::string n, f;
                uint64_t off = 0;
                ss >> n >> f >> off;
                auto d = read_file(f);
                Buffer& b = B(n);
                if (off + d.size() > b.size) throw std::runtime_error("load past the end of " + n);
                std::memcpy(static_cast<char*>(b.map) + off, d.data(), d.size());
            } else if (cmd == "patch") {
                std::string n, s;
                uint64_t off, add = 0;
                ss >> n >> off >> s >> add;
                uint64_t a = B(s).addr + add;
                std::memcpy(static_cast<char*>(B(n).map) + off, &a, 8);
            } else if (cmd == "begin") {
                vk.begin();
                labels.clear();
            } else if (cmd == "dispatch") {
                std::string n, tok;
                uint32_t gx, gy, gz;
                ss >> n >> gx >> gy >> gz;
                std::vector<uint8_t> push;
                while (ss >> tok) {
                    char k = tok[0];
                    std::string v = tok.substr(2);
                    if (k == 'n') {      // null pointer
                        while (push.size() % 8) push.push_back(0);
                        push.insert(push.end(), 8, 0);
                    } else if (k == 'a') {
                        uint64_t add = 0;
                        auto plus = v.find('+');
                        if (plus != std::string::npos) add = std::stoull(v.substr(plus + 1)), v = v.substr(0, plus);
                        while (push.size() % 8) push.push_back(0);
                        uint64_t a = B(v).addr + add;
                        push.insert(push.end(), (uint8_t*)&a, (uint8_t*)&a + 8);
                    } else {
                        uint32_t x;
                        if (k == 'u') x = uint32_t(std::stoul(v, nullptr, 0));
                        else if (k == 'i') { int32_t y = std::stoi(v); std::memcpy(&x, &y, 4); }
                        else if (k == 'f') { float y = std::stof(v); std::memcpy(&x, &y, 4); }
                        else throw std::runtime_error("bad push token " + tok);
                        push.insert(push.end(), (uint8_t*)&x, (uint8_t*)&x + 4);
                    }
                }
                auto it = kern.find(n);
                if (it == kern.end()) throw std::runtime_error("no kernel " + n);
                vk.dispatch(it->second, push.data(), uint32_t(push.size()), gx, gy, gz);
            } else if (cmd == "barrier") {
                vk.barrier();
            } else if (cmd == "fill") {
                std::string n;
                uint32_t v;
                ss >> n >> v;
                vk.fill(B(n), v);
            } else if (cmd == "copy") {
                std::string d, s;
                ss >> d >> s;
                vk.copy(B(d), B(s), std::min(B(d).size, B(s).size));
            } else if (cmd == "stamp") {
                std::string l;
                ss >> l;
                labels.push_back(l);
                vk.stamp();
            } else if (cmd == "submit") {
                auto ms = vk.submit();
                for (size_t i = 0; i < ms.size(); ++i)
                    std::printf("stamp %s %.4f\n", i < labels.size() ? labels[i].c_str() : "?", ms[i]);
                std::fflush(stdout);
            } else if (cmd == "dump") {
                std::string n, f;
                uint64_t size = 0;
                ss >> n >> f >> size;
                Buffer& b = B(n);
                if (!size || size > b.size) size = b.size;
                std::ofstream o(f, std::ios::binary);
                o.write(static_cast<const char*>(b.map), std::streamsize(size));
            } else {
                throw std::runtime_error("line " + std::to_string(ln) + ": unknown command " + cmd);
            }
        }
        for (auto& [n, b] : bufs) vk.destroy(b);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
