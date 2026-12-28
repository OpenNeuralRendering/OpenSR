// SPDX-License-Identifier: GPL-3.0-or-later
// osr_rt_validate_vk: drives OpenSrRuntime.dll's Vulkan host backend as a Vulkan game would (docs/FASE9-VULKAN.md): its
// device made with a graphics queue and the usual 1.2 / 1.3 features, passed through PrepareVkDevice / FinishVkDevice,
// the kit's raw inputs in images (colour RGBA16F, depth R32F, motion RG16F, exposure R32F 1x1, output RGBA16F), one
// command buffer per frame on the game's queue. The output frames are written as osr_rt_validate writes them, so the
// two compare byte for byte on the same inputs.
//   osr_rt_validate_vk <kit dir> <rw> <rh> <ow> <oh> <frames> <jitter file> <nvngx_dlss.dll> <out dir> [--preset K|L|M]
//   [--d32] (depth D32_SFLOAT, read in DEPTH_STENCIL_READ_ONLY_OPTIMAL) [--general] (inputs in GENERAL)
//   [--loop N] (N more frames of the last inputs, then the runtime's GPU time) [--cycles N] (N times a new context
//   made before the old one goes and 2 frames on it; private bytes, handles and device-local memory after each)
//   [--sustain W N] (W + N more frames of the last inputs, 3 a command buffer and 2 command buffers in flight, as
//   osr_rt_validate: the GPU time and the wall clock of the last N, and the CPU time of one Evaluate)
//   [--ofmt F] (output image 1 RGBA8, 2 BGRA8, 3 RGB10A2, 10 R11G11B10F, 11 RGBA32F; frames written as f%04d.raw)
//   [--told] (OSR_OPTION_VK_USAGE), [--exact] (images made with the usage NGX asks for and no other), [--unknown M] (no usage given for the
//   images of the mask M: 1 colour, 2 depth, 4 motion, 8 exposure, 16 output), [--stress N] (N frames of images and features made again
//   before the run, see below; same output expected), [--nousage] (the images' usage not told: copies), [--inplace] (the output is the colour image itself),
//   [--drs W H] (odd frames at W x H, as the D3D12 one's), [--preset2 P] (the frames again on a context of preset P) [--ae] (AutoExposure, no exposure image)
//   [--unprepared] (the device made without the runtime's additions: Create must refuse and leave the device alive)
//   [--fc F] [--fd F] [--fm F] [--fe F] [--fref] [--mvn S] [--fo F] [--ldr]: as osr_rt_validate, F a VkFormat
//   osr_rt_validate_vk --fmtout <dir of --fo F> <dir without it> <ow> <oh> <frames> <F>: as osr_rt_validate
//   [--fmthw] (after the frames: every format of formats.hpp blitted to RGBA32F by the GPU against the CPU's reading)
//   [--chain split] (the game's features in the extensions' structures instead of Vulkan12/13Features) [--chain v14] (a
//   Vulkan 1.4 game: Vulkan14Features too)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <vulkan/vulkan.h>

#include "formats.hpp"
#include "opensr_api.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void vk(VkResult r, const char* w) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(w) + " failed (VkResult " + std::to_string(int(r)) + ")");
}

std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

std::wstring wide(const char* s) {
    std::wstring w(MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), int(w.size()));
    w.resize(wcslen(w.c_str()));
    return w;
}

struct Game {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};

    uint32_t mtype(uint32_t bits, VkMemoryPropertyFlags want) const {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
        throw std::runtime_error("no memory type");
    }
    void begin() {
        vk(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    }
    void submit() {
        vk(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1, si.pCommandBuffers = &cb;
        vk(vkQueueSubmit(q, 1, &si, fence), "vkQueueSubmit");
        vk(vkWaitForFences(dev, 1, &fence, VK_TRUE, 30'000'000'000ull), "vkWaitForFences");
        vk(vkResetFences(dev, 1, &fence), "vkResetFences");
    }
};

struct Image {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool depth = false;
    VkImageUsageFlags usage = 0;
};

bool g_exact = false;   // --exact: images with the usage NGX asks a game for, no other
void drop_image(Game& g, Image& i) {
    vkDestroyImageView(g.dev, i.view, nullptr), vkDestroyImage(g.dev, i.img, nullptr), vkFreeMemory(g.dev, i.mem, nullptr);
    i = Image{};
}

Image make_image(Game& g, uint32_t w, uint32_t h, VkFormat f, bool depth, VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT, bool out = false) {
    Image i;
    i.fmt = f, i.w = w, i.h = h, i.depth = depth;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D, ci.format = f, ci.extent = {w, h, 1}, ci.mipLevels = 1, ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT, ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : usage);
    if (g_exact) ci.usage = out ? VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT   // (the transfers are this program's own)
                                : VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0);
    i.usage = ci.usage;
    vk(vkCreateImage(g.dev, &ci, nullptr, &i.img), "vkCreateImage");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g.dev, i.img, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size, ai.memoryTypeIndex = g.mtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk(vkAllocateMemory(g.dev, &ai, nullptr, &i.mem), "vkAllocateMemory");
    vk(vkBindImageMemory(g.dev, i.img, i.mem, 0), "vkBindImageMemory");
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = i.img, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = f;
    vc.subresourceRange = {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
    vk(vkCreateImageView(g.dev, &vc, nullptr, &i.view), "vkCreateImageView");
    return i;
}

void move(Game& g, Image& i, VkImageLayout to) {
    if (i.layout == to) return;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = i.layout, b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = i.img;
    b.subresourceRange = {VkImageAspectFlags(i.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
    vkCmdPipelineBarrier(g.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    i.layout = to;
}

struct HostBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* map = nullptr;
};

HostBuf host_buf(Game& g, uint64_t size) {
    HostBuf b;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size, bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    vk(vkCreateBuffer(g.dev, &bi, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g.dev, b.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = g.mtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk(vkAllocateMemory(g.dev, &ai, nullptr, &b.mem), "vkAllocateMemory");
    vk(vkBindBufferMemory(g.dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    vk(vkMapMemory(g.dev, b.mem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&b.map)), "vkMapMemory");
    return b;
}

// 256 x 256 texels of every bit pattern (random ones past 16 bits) blitted to RGBA32F, as osr_rt_validate --fmthw
int hw_check(Game& g) {
    constexpr uint32_t W = 256, N = W * W;
    HostBuf up = host_buf(g, N * 16), rb = host_buf(g, N * 16);
    Image to = make_image(g, W, W, VK_FORMAT_R32G32B32A32_SFLOAT, false);
    int bad = 0;
    for (const auto& x : fmtv::kFormats) {
        if (!x.vk) continue;
        VkFormatProperties p{};
        vkGetPhysicalDeviceFormatProperties(g.phys, VkFormat(x.vk), &p);
        const auto has = [&](VkFormatFeatureFlags f) { return (p.optimalTilingFeatures & f) == f; };
        const fmtv::Codec c(x.layout);
        printf("VkFormat %10d %-16s sampled %d storage %d colour target %d copies %d: ", x.vk, x.layout, has(VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
               has(VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT), has(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT), has(VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT));
        if (!has(VK_FORMAT_FEATURE_BLIT_SRC_BIT) || x.vk >= 124 && x.vk <= 130) {
            printf("no blit\n");
            continue;
        }
        for (uint32_t i = 0, s = 1; i < N * uint32_t(c.bytes); ++i) s = s * 1664525u + 1013904223u, up.map[i] = c.bytes > 2 ? uint8_t(s >> 24) : uint8_t(i / c.bytes >> (8 * (i % c.bytes)));
        Image im = make_image(g, W, W, VkFormat(x.vk), false, 0);
        g.begin();
        move(g, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, r.imageExtent = {W, W, 1};
        vkCmdCopyBufferToImage(g.cb, up.buf, im.img, im.layout, 1, &r);
        move(g, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), move(g, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageBlit b{r.imageSubresource, {{0, 0, 0}, {W, W, 1}}, r.imageSubresource, {{0, 0, 0}, {W, W, 1}}};
        vkCmdBlitImage(g.cb, im.img, im.layout, to.img, to.layout, 1, &b, VK_FILTER_NEAREST);
        move(g, to, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        vkCmdCopyImageToBuffer(g.cb, to.img, to.layout, rb.buf, 1, &r);
        g.submit();
        bad += fmtv::read_check(c, std::vector<uint8_t>(up.map, up.map + size_t(N) * c.bytes), reinterpret_cast<const float*>(rb.map));
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 8 && !strcmp(argv[1], "--fmtout")) return fmtv::out_check(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), fmtv::by_vk(atoi(argv[7])));
    if (argc < 10) {
        fprintf(stderr, "usage: osr_rt_validate_vk <kit dir> <rw> <rh> <ow> <oh> <frames> <jitter file> <nvngx_dlss.dll> <out dir> [options]\n");
        return 2;
    }
    try {
        const std::string kit = argv[1], outdir = argv[9];
        const uint32_t rw = atoi(argv[2]), rh = atoi(argv[3]), ow = atoi(argv[4]), oh = atoi(argv[5]);
        const int nf = atoi(argv[6]);
        uint32_t preset = OSR_PRESET_K;
        bool inplace = false, d32 = false, general = false, split = false, v14 = false, unprepared = false, nousage = false, ae = false;
        int ofmt = 0;
        int sus_w = 0, sus_n = 0, unknown = 0, stress = 0;
        uint32_t dw = 0, dh = 0, preset2 = 0;
        bool told = false;
        int loop = 0, cycles = 0, fc = 0, fd = 0, fm = 0, fe = 0, fo = 0;
        bool fref = false, ldr = false, fmthw = false;
        float mvn = 0;
        const char* load_spv = nullptr;
        int load_lds = 0, load_iters = 0, load_groups = 0;
        for (int i = 10; i < argc; ++i) {
            if (!strcmp(argv[i], "--load") && i + 4 < argc) {
                load_spv = argv[i + 1], load_lds = atoi(argv[i + 2]), load_iters = atoi(argv[i + 3]), load_groups = atoi(argv[i + 4]), i += 4;
                continue;
            }
            if (!strcmp(argv[i], "--preset") && i + 1 < argc) ++i, preset = argv[i][0] == 'L' ? OSR_PRESET_L : argv[i][0] == 'M' ? OSR_PRESET_M : OSR_PRESET_K;
            else if (!strcmp(argv[i], "--d32")) d32 = true;
            else if (!strcmp(argv[i], "--general")) general = true;
            else if (!strcmp(argv[i], "--nousage")) nousage = true;
            else if (!strcmp(argv[i], "--inplace")) inplace = general = true;
            else if (!strcmp(argv[i], "--told")) told = true;
            else if (!strcmp(argv[i], "--drs") && i + 2 < argc) dw = atoi(argv[i + 1]), dh = atoi(argv[i + 2]), i += 2;
            else if (!strcmp(argv[i], "--preset2") && i + 1 < argc) ++i, preset2 = argv[i][0] == 'L' ? OSR_PRESET_L : argv[i][0] == 'M' ? OSR_PRESET_M : OSR_PRESET_K;
            else if (!strcmp(argv[i], "--exact")) g_exact = true;
            else if (!strcmp(argv[i], "--unknown") && i + 1 < argc) unknown = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--stress") && i + 1 < argc) stress = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--ae")) ae = true;
            else if (!strcmp(argv[i], "--ofmt") && i + 1 < argc) ofmt = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fc") && i + 1 < argc) fc = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fd") && i + 1 < argc) fd = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fm") && i + 1 < argc) fm = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fe") && i + 1 < argc) fe = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fo") && i + 1 < argc) fo = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--mvn") && i + 1 < argc) mvn = float(atof(argv[++i]));
            else if (!strcmp(argv[i], "--fref")) fref = true;
            else if (!strcmp(argv[i], "--ldr")) ldr = true;
            else if (!strcmp(argv[i], "--fmthw")) fmthw = true;
            else if (!strcmp(argv[i], "--unprepared")) unprepared = true;
            else if (!strcmp(argv[i], "--loop") && i + 1 < argc) loop = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--sustain") && i + 2 < argc) sus_w = atoi(argv[++i]), sus_n = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--cycles") && i + 1 < argc) cycles = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--chain") && i + 1 < argc) split = !strcmp(argv[++i], "split"), v14 = !strcmp(argv[i], "v14");
        }
        std::vector<float> jit;
        {
            std::ifstream jf(argv[7]);
            float a, b;
            while (jf >> a >> b) jit.push_back(a), jit.push_back(b);
        }
        if (int(jit.size()) < 2 * nf) throw std::runtime_error("jitter file has fewer frames");
        const std::wstring dll = wide(argv[8]);

        OsrApi2 api{};
        if (OsrGetApi(OSR_ABI_VERSION_VK, &api.v1) != OSR_OK || !api.PrepareVkDevice || !api.FinishVkDevice) throw std::runtime_error("OsrGetApi(2)");
        auto error = [&] {
            char e[512] = {};
            api.v1.GetLastError(e, sizeof e);
            return std::string(e);
        };

        // the game: instance, the AMD GPU, a device with one graphics queue and what games usually turn on
        Game g;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "osr_rt_validate_vk", app.apiVersion = v14 ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;
        if (const char* a = getenv("OSR_TEST_APP_NAME")) app.pApplicationName = a;   // driver profiles by name (A/B)
        if (const char* e = getenv("OSR_TEST_ENGINE_NAME")) app.pEngineName = e;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        vk(vkCreateInstance(&ici, nullptr, &g.inst), "vkCreateInstance");
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(g.inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(g.inst, &n, devs.data());
        for (auto d : devs) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.vendorID == 0x1002 && !g.phys) g.phys = d, printf("GPU %s\n", p.deviceName);
        }
        if (!g.phys) throw std::runtime_error("no AMD Vulkan device");
        vkGetPhysicalDeviceMemoryProperties(g.phys, &g.mp);
        vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(n);
        vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &n, qfp.data());
        while (g.qf < n && !(qfp[g.qf].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++g.qf;
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qcis[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
        VkDeviceQueueCreateInfo& qci = qcis[0];
        qci.queueFamilyIndex = g.qf, qci.queueCount = 1, qci.pQueuePriorities = &prio;
        uint32_t lqf = 0;   // --load: a compute-only family, queue 0 (as a game's async compute queue)
        while (lqf < n && ((qfp[lqf].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) != VK_QUEUE_COMPUTE_BIT)) ++lqf;
        if (load_spv && lqf == n) throw std::runtime_error("--load: no compute-only queue family");
        const bool swapq = getenv("OSR_TEST_SWAP_QUEUES") != nullptr;   // the game's frame on the compute queue, the load on graphics
        if (swapq) std::swap(g.qf, lqf), qci.queueFamilyIndex = g.qf, printf("queues: the game's on family %u, the load's on %u\n", g.qf, lqf);
        qcis[1].queueFamilyIndex = lqf, qcis[1].queueCount = 1, qcis[1].pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan14Features f14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, v14 ? &f14 : nullptr};
        v13.dynamicRendering = VK_TRUE, v13.synchronization2 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        v12.timelineSemaphore = VK_TRUE, v12.descriptorIndexing = VK_TRUE;
        VkPhysicalDeviceDynamicRenderingFeatures dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
        dr.dynamicRendering = VK_TRUE;
        VkPhysicalDeviceTimelineSemaphoreFeatures ts{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, &dr};
        ts.timelineSemaphore = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, split ? static_cast<void*>(&ts) : static_cast<void*>(&v12)};
        f2.features.samplerAnisotropy = VK_TRUE;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
        dci.queueCreateInfoCount = load_spv || swapq ? 2 : 1, dci.pQueueCreateInfos = qcis;
        const VkPhysicalDeviceVulkan12Features v12_was = v12;
        VkDeviceCreateInfo out{};
        void* setup = nullptr;
        if (api.PrepareVkDevice(g.phys, &dci, &out, &setup) != OSR_OK) throw std::runtime_error("PrepareVkDevice: " + error());
        printf("device: %u extensions, %u queue families asked (the game: 0, 1)\n", out.enabledExtensionCount, out.queueCreateInfoCount);
        const VkResult cr = vkCreateDevice(g.phys, unprepared ? &dci : &out, nullptr, &g.dev);
        api.FinishVkDevice(setup, cr == VK_SUCCESS && !unprepared ? g.dev : nullptr);
        vk(cr, "vkCreateDevice with the runtime's additions");
        if (memcmp(&v12, &v12_was, sizeof v12) || f2.features.shaderInt64) throw std::runtime_error("FinishVkDevice did not put the game's structures back");
        vkGetDeviceQueue(g.dev, g.qf, 0, &g.q);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, pci.queueFamilyIndex = g.qf;
        vk(vkCreateCommandPool(g.dev, &pci, nullptr, &g.pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = g.pool, cai.commandBufferCount = 1;
        vk(vkAllocateCommandBuffers(g.dev, &cai, &g.cb), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk(vkCreateFence(g.dev, &fci, nullptr, &g.fence), "vkCreateFence");

        // OSR_TEST_HOG_MB: device-local memory taken (and written) before the context is made, a game's VRAM in use;
        // OSR_TEST_HOG_AFTER=1: taken after the context and its first frames instead
        std::vector<std::pair<VkBuffer, VkDeviceMemory>> hog;
        auto take_vram = [&](int mb) {
            for (int done = 0; done < mb; done += 256) {
                VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                bi.size = 256ull << 20, bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                VkBuffer b;
                vk(vkCreateBuffer(g.dev, &bi, nullptr, &b), "vkCreateBuffer (hog)");
                VkMemoryRequirements req;
                vkGetBufferMemoryRequirements(g.dev, b, &req);
                VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                ai.allocationSize = req.size, ai.memoryTypeIndex = g.mtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VkDeviceMemory m;
                if (vkAllocateMemory(g.dev, &ai, nullptr, &m) != VK_SUCCESS) {
                    vkDestroyBuffer(g.dev, b, nullptr);
                    printf("hog: allocation refused after %d MB\n", done);
                    break;
                }
                vk(vkBindBufferMemory(g.dev, b, m, 0), "vkBindBufferMemory (hog)");
                hog.push_back({b, m});
            }
            g.begin();
            for (auto& h : hog) vkCmdFillBuffer(g.cb, h.first, 0, VK_WHOLE_SIZE, 0x3f800000u);
            g.submit();
            VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bp};
            vkGetPhysicalDeviceMemoryProperties2(g.phys, &mp2);
            for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; ++h)
                printf("hog: heap %u%s usage %.0f MB budget %.0f MB\n", h, mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT ? " (local)" : "",
                       bp.heapUsage[h] / 1048576.0, bp.heapBudget[h] / 1048576.0);
        };
        const int hog_mb = getenv("OSR_TEST_HOG_MB") ? atoi(getenv("OSR_TEST_HOG_MB")) : 0;
        const bool hog_after = getenv("OSR_TEST_HOG_AFTER") != nullptr;
        if (hog_mb && !hog_after) take_vram(hog_mb);

        OsrVkDevice vd{sizeof vd, VK_API_VERSION_1_3, g.inst, g.phys, g.dev};
        OsrCreateInfo ci{};
        ci.size = sizeof ci;
        ci.preset = preset;
        ci.flags = (ldr ? 0 : OSR_CREATE_HDR) | OSR_CREATE_MV_LOW_RES | OSR_CREATE_DEPTH_INVERTED | (ae ? OSR_CREATE_AUTO_EXPOSURE : 0);
        ci.backend = OSR_BACKEND_VULKAN_HOST;
        ci.vk_device = &vd;
        ci.max_render_width = rw, ci.max_render_height = rh, ci.output_width = ow, ci.output_height = oh;
        if (told) ci.options = OSR_OPTION_VK_USAGE;
        ci.dlss_path = dll.c_str();
        std::wstring cache_env, data_env;
        if (const char* ce = getenv("OSR_CACHE")) cache_env = wide(ce), ci.cache_dir = cache_env.c_str();
        if (const char* de = getenv("OSR_DATA")) data_env = wide(de), ci.data_dir = data_env.c_str();
        void* ctx = nullptr;
        auto create = [&] {
            const ULONGLONG t0 = GetTickCount64();
            if (api.v1.Create(&ci, &ctx) != OSR_OK) throw std::runtime_error("Create: " + error());
            printf("create %llu ms\n", (unsigned long long)(GetTickCount64() - t0));
        };
        if (unprepared) {
            if (api.v1.Create(&ci, &ctx) == OSR_OK) throw std::runtime_error("Create took a device made without PrepareVkDevice");
            printf("Create refused: %s\n", error().c_str());
            fflush(stdout);   // a destroyed device ends the process here
            g.begin();
            g.submit();
            printf("ok, the game's device still works\n");
            return 0;
        }
        create();

        auto stored = [&](std::vector<uint8_t> d, const char* base, int f) { return f ? fmtv::convert(d, fmtv::Codec(base), fmtv::by_vk(f), fref) : d; };
        const int ic = fref ? 0 : fc, id = fref ? 0 : fd, im = fref ? 0 : fm, ie = fref ? 0 : fe;
        const bool fds = id == 124 || id == 126 || id == 129;
        d32 |= fds;
        const VkImageUsageFlags S = VK_IMAGE_USAGE_STORAGE_BIT;
        Image color = make_image(g, rw, rh, ic ? VkFormat(ic) : VK_FORMAT_R16G16B16A16_SFLOAT, false, ic ? 0 : S);
        Image depth = id ? make_image(g, rw, rh, VkFormat(id), fds, 0) : d32 ? make_image(g, rw, rh, VK_FORMAT_D32_SFLOAT, true) : make_image(g, rw, rh, VK_FORMAT_R32_SFLOAT, false);
        Image mv = make_image(g, rw, rh, im ? VkFormat(im) : fm ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT, false, im ? 0 : S);
        Image expo = make_image(g, 1, 1, ie ? VkFormat(ie) : VK_FORMAT_R32_SFLOAT, false, ie ? 0 : S);
        const VkFormat ofm = fo ? VkFormat(fo) : ofmt == 1 ? VK_FORMAT_R8G8B8A8_UNORM : ofmt == 2 ? VK_FORMAT_B8G8R8A8_UNORM : ofmt == 3 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                             : ofmt == 10 ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : ofmt == 11 ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
        const uint64_t obytes = uint64_t(ow) * oh * (fo ? uint64_t(fmtv::by_vk(fo).bytes) : ofmt == 11 ? 16 : ofmt ? 4 : 8);
        if (inplace && (rw != ow || rh != oh || ic || fo || ofmt || g_exact)) throw std::runtime_error("--inplace: render size = output size, no --fc / --fo / --ofmt / --exact");
        Image own_out = make_image(g, ow, oh, ofm, false, fo ? 0 : S, true), &outi = inplace ? color : own_out;
        const VkImageLayout L_IN = general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        const VkImageLayout L_DEPTH = general ? VK_IMAGE_LAYOUT_GENERAL : d32 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : L_IN;
        const uint64_t up_size = uint64_t(rw) * rh * 48 + 256;
        HostBuf up = host_buf(g, up_size), rb = host_buf(g, obytes);
        g.begin();
        move(g, outi, VK_IMAGE_LAYOUT_GENERAL);
        g.submit();

        auto upload = [&](Image& i, const std::vector<uint8_t>& d, uint64_t off, VkImageLayout to) {
            memcpy(up.map + off, d.data(), d.size());
            move(g, i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy r{};
            r.bufferOffset = off;
            r.imageSubresource = {VkImageAspectFlags(i.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1};
            r.imageExtent = {i.w, i.h, 1};
            vkCmdCopyBufferToImage(g.cb, up.buf, i.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
            move(g, i, to);
        };
        auto vimg = [&](const Image& i) {
            const uint32_t use = nousage || (unknown >> (&i == &color ? 0 : &i == &depth ? 1 : &i == &mv ? 2 : &i == &expo ? 3 : 4) & 1) ? 0
                                 : told || g_exact ? i.usage : VK_IMAGE_USAGE_SAMPLED_BIT | (i.depth ? 0 : VK_IMAGE_USAGE_STORAGE_BIT);
            return OsrVkImage{uint64_t(i.img), uint64_t(i.view), uint32_t(i.fmt), i.w, i.h, use, 0, 0};
        };
        const OsrVkImage vc = vimg(color), vdp = vimg(depth), vm = vimg(mv), ve = vimg(expo), vo = vimg(outi);
        bool recording = false;   // --sustain: the caller's command buffer, not submitted here
        LARGE_INTEGER qpf;
        QueryPerformanceFrequency(&qpf);
        LONGLONG eval_ticks = 0;
        auto frame = [&](int f, bool load, bool dump) {
            if (!recording) g.begin();
            const uint32_t fw = dw && f & 1 ? dw : rw, fh = dw && f & 1 ? dh : rh;
            for (auto& h : hog) vkCmdFillBuffer(g.cb, h.first, 0, 256, 0);   // the game's memory in use every frame
            if (load) {
                char nm[32];
                snprintf(nm, sizeof nm, "%04d.raw", f);
                const uint64_t at = uint64_t(rw) * rh * 12;   // a whole number of texels of every size
                std::vector<uint8_t> col = read_file(kit + "/color/" + nm), mvd = read_file(kit + "/motion_vectors/" + nm);
                auto each = [](std::vector<uint8_t>& d, size_t i, auto f) { uint16_t v; memcpy(&v, &d[i], 2), v = fmtv::to_half(f(fmtv::from_half(v))), memcpy(&d[i], &v, 2); };
                if (ldr)   // c / (1 + c)
                    for (size_t i = 0; i < col.size(); i += 2) if (i % 8 != 6) each(col, i, [](double v) { return v > 0 ? v / (1.0 + v) : 0.0; });
                if (mvn != 0)
                    for (size_t i = 0; i < mvd.size(); i += 2) each(mvd, i, [&](double v) { return v / mvn; });
                std::vector<uint8_t> dep = read_file(kit + "/depth/" + nm);
                auto shrink = [&](std::vector<uint8_t>& d, uint32_t b, bool motion) {   // the nearest texel, vectors scaled, in the corner
                    std::vector<uint8_t> o(d.size());
                    for (uint32_t y = 0; y < fh; ++y)
                        for (uint32_t x = 0; x < fw; ++x) {
                            const size_t to = (size_t(y) * rw + x) * b;
                            memcpy(&o[to], &d[(size_t((y + 0.5) * rh / fh) * rw + size_t((x + 0.5) * rw / fw)) * b], b);
                            if (motion) each(o, to, [&](double v) { return v * fw / rw; }), each(o, to + 2, [&](double v) { return v * fh / rh; });
                        }
                    d.swap(o);
                };
                if (fw != rw || fh != rh) shrink(col, 8, false), shrink(dep, 4, false), shrink(mvd, 4, true);
                upload(color, stored(col, "r16g16b16a16f", fc), 0, L_IN);
                upload(depth, stored(dep, "r32f", fd), at, L_DEPTH);
                upload(mv, fm ? stored(fmtv::convert(mvd, fmtv::Codec("r16g16f"), fmtv::Codec("r32g32f"), false), "r32g32f", fm) : mvd, at * 2, L_IN);
                upload(expo, stored(read_file(kit + "/exposure/" + nm), "r32f", fe), at * 3, L_IN);
            }
            OsrFrame fr{};
            fr.size = sizeof fr;
            fr.flags = f == 0 && load ? OSR_FRAME_RESET : 0;
            fr.render_width = fw, fr.render_height = fh;
            fr.jitter_x = jit[2 * f], fr.jitter_y = jit[2 * f + 1];
            fr.mv_scale_x = fr.mv_scale_y = mvn;
            fr.color = {const_cast<OsrVkImage*>(&vc), uint32_t(L_IN)};
            fr.depth = {const_cast<OsrVkImage*>(&vdp), uint32_t(L_DEPTH)};
            fr.motion = {const_cast<OsrVkImage*>(&vm), uint32_t(L_IN)};
            if (!ae) fr.exposure = {const_cast<OsrVkImage*>(&ve), uint32_t(L_IN)};
            fr.output = {const_cast<OsrVkImage*>(&vo), uint32_t(VK_IMAGE_LAYOUT_GENERAL)};
            LARGE_INTEGER e0, e1;
            QueryPerformanceCounter(&e0);
            if (api.v1.Evaluate(ctx, &fr, g.cb) != OSR_OK) throw std::runtime_error("Evaluate: " + error());
            QueryPerformanceCounter(&e1), eval_ticks += e1.QuadPart - e0.QuadPart;
            if (recording) return;
            if (dump) {
                move(g, outi, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                VkBufferImageCopy r{};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.imageExtent = {ow, oh, 1};
                vkCmdCopyImageToBuffer(g.cb, outi.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &r);
                move(g, outi, VK_IMAGE_LAYOUT_GENERAL);
            }
            g.submit();
            if (dump) {
                char nm[64];
                snprintf(nm, sizeof nm, ofmt || fo ? "/f%04d.raw" : "/f%04d.rgba16f", f);
                std::ofstream o(outdir + nm, std::ios::binary);
                o.write(reinterpret_cast<const char*>(rb.map), std::streamsize(obytes));
            }
        };
        if (stress) {
            // a game's worst habits: three frames in flight, its images destroyed as soon as the GPU is done with them and made
            // again (at another render size every time, so handles and memory come back as something else), a second small feature
            // in the same command buffers, and both features made again every 48 frames with work of the old ones just done.
            // The run after it, on one more context, must give the usual output
            constexpr int kFlight = 3;
            struct Slot { VkCommandBuffer cb; VkFence f; std::vector<Image> gone; };
            Slot sl[kFlight] = {};
            VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cai.commandPool = g.pool, cai.commandBufferCount = 1;
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            for (Slot& x : sl) vk(vkAllocateCommandBuffers(g.dev, &cai, &x.cb), "vkAllocateCommandBuffers"), vk(vkCreateFence(g.dev, &fci, nullptr, &x.f), "vkCreateFence");
            const std::vector<uint8_t> kc = read_file(kit + "/color/0000.raw"), kd = read_file(kit + "/depth/0000.raw"), km = read_file(kit + "/motion_vectors/0000.raw");
            const uint64_t px = uint64_t(rw) * rh;
            memcpy(up.map, kc.data(), px * 8), memcpy(up.map + px * 12, kd.data(), px * 4), memcpy(up.map + px * 24, km.data(), px * 4);
            Image im[4];   // colour, depth, motion, output
            void* small = nullptr;
            OsrCreateInfo si = ci;
            si.output_width = std::max(ow / 3, 64u), si.output_height = std::max(oh / 3, 64u), si.max_render_width = si.output_width / 2, si.max_render_height = si.output_height / 2;
            if (api.v1.Create(&si, &small) != OSR_OK) throw std::runtime_error("Create (second feature): " + error());
            Image so = make_image(g, si.output_width, si.output_height, ofm, false, S, true);
            uint32_t w = rw, h = rh;
            const VkCommandBuffer own = g.cb;
            for (int n = 0; n < stress; ++n) {
                Slot& x = sl[n % kFlight];
                vk(vkWaitForFences(g.dev, 1, &x.f, VK_TRUE, 10'000'000'000ull), "vkWaitForFences (stress)");
                vk(vkResetFences(g.dev, 1, &x.f), "vkResetFences");
                for (Image& i : x.gone) drop_image(g, i);
                x.gone.clear();
                if (n && n % 48 == 0) {   // as OptiScaler: the device idle, the new feature made, the old one destroyed
                    vk(vkDeviceWaitIdle(g.dev), "vkDeviceWaitIdle");
                    void *o1 = ctx, *o2 = small;
                    create();
                    if (api.v1.Create(&si, &small) != OSR_OK) throw std::runtime_error("Create (second feature): " + error());
                    api.v1.Destroy(o1), api.v1.Destroy(o2);
                }
                g.cb = x.cb;
                g.begin();
                const bool fresh = n % 2 == 0;
                if (fresh) {
                    if (n) for (Image& i : im) sl[(n + kFlight - 1) % kFlight].gone.push_back(i);   // last used by the frame before
                    w = rw - (n * 37 % (rw / 3)) / 2 * 2, h = rh - (n * 23 % (rh / 3)) / 2 * 2;
                    im[0] = make_image(g, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, false), im[1] = d32 ? make_image(g, w, h, VK_FORMAT_D32_SFLOAT, true) : make_image(g, w, h, VK_FORMAT_R32_SFLOAT, false);
                    im[2] = make_image(g, w, h, VK_FORMAT_R16G16_SFLOAT, false), im[3] = make_image(g, ow, oh, ofm, false, S, true);
                    move(g, im[3], VK_IMAGE_LAYOUT_GENERAL), move(g, so, VK_IMAGE_LAYOUT_GENERAL);
                }
                for (int i = 0; i < 3; ++i) {
                    move(g, im[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    VkBufferImageCopy r{};
                    r.bufferOffset = i * px * 12, r.bufferRowLength = rw;
                    r.imageSubresource = {VkImageAspectFlags(im[i].depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1};
                    r.imageExtent = {w, h, 1};
                    vkCmdCopyBufferToImage(g.cb, up.buf, im[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
                    move(g, im[i], i == 1 ? L_DEPTH : L_IN);
                }
                OsrVkImage vi[4], vs;
                for (int i = 0; i < 4; ++i) vi[i] = {uint64_t(im[i].img), uint64_t(im[i].view), uint32_t(im[i].fmt), im[i].w, im[i].h, unknown >> (i == 3 ? 4 : i) & 1 ? 0u : im[i].usage, 0, 0};
                vs = {uint64_t(so.img), uint64_t(so.view), uint32_t(so.fmt), so.w, so.h, so.usage, 0, 0};
                OsrFrame fr{};
                fr.size = sizeof fr, fr.render_width = w, fr.render_height = h;
                fr.jitter_x = jit[0], fr.jitter_y = jit[1], fr.mv_scale_x = fr.mv_scale_y = 1;
                fr.color = {&vi[0], uint32_t(L_IN)}, fr.depth = {&vi[1], uint32_t(L_DEPTH)}, fr.motion = {&vi[2], uint32_t(L_IN)}, fr.output = {&vi[3], uint32_t(VK_IMAGE_LAYOUT_GENERAL)};
                if (api.v1.Evaluate(ctx, &fr, g.cb) != OSR_OK) throw std::runtime_error("Evaluate (stress): " + error());
                fr.output.resource = &vs, fr.render_width = std::min(w, si.max_render_width), fr.render_height = std::min(h, si.max_render_height);
                if (api.v1.Evaluate(small, &fr, g.cb) != OSR_OK) throw std::runtime_error("Evaluate (second feature): " + error());
                vk(vkEndCommandBuffer(g.cb), "vkEndCommandBuffer");
                VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                sub.commandBufferCount = 1, sub.pCommandBuffers = &g.cb;
                vk(vkQueueSubmit(g.q, 1, &sub, x.f), "vkQueueSubmit (stress)");
            }
            for (Slot& x : sl) vk(vkWaitForFences(g.dev, 1, &x.f, VK_TRUE, 10'000'000'000ull), "vkWaitForFences (stress)");
            vk(vkDeviceWaitIdle(g.dev), "vkDeviceWaitIdle");
            for (Slot& x : sl) { for (Image& i : x.gone) drop_image(g, i); vkDestroyFence(g.dev, x.f, nullptr); vkFreeCommandBuffers(g.dev, g.pool, 1, &x.cb); }
            for (Image& i : im) drop_image(g, i);
            drop_image(g, so);
            g.cb = own;
            api.v1.Destroy(small), api.v1.Destroy(ctx);
            create();
            printf("stress: %d frames\n", stress);
        }
        for (int f = 0; f < nf; ++f) frame(f, true, true);
        if (preset2) {   // the new context before the old one goes, as OptiScaler; its output is the one written
            void* old = ctx;
            ci.preset = preset2;
            create();
            api.v1.Destroy(old);
            for (int f = 0; f < nf; ++f) frame(f, true, true);
        }
        if (fmthw && hw_check(g)) throw std::runtime_error("a format is read otherwise by the GPU");
        if (hog_mb && hog_after) take_vram(hog_mb);
        for (int c = 0; c < cycles; ++c) {   // the queue is idle: the old context may go once the new one is made
            void* old = ctx;
            create();
            api.v1.Destroy(old);
            for (int f = 0; f < 2; ++f) frame(f, true, false);
            PROCESS_MEMORY_COUNTERS_EX pm{};
            pm.cb = sizeof pm;
            GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm), sizeof pm);
            DWORD handles = 0;
            GetProcessHandleCount(GetCurrentProcess(), &handles);
            VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bp};
            vkGetPhysicalDeviceMemoryProperties2(g.phys, &mp2);
            double local = 0;
            for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; ++h)
                if (mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) local += double(bp.heapUsage[h]);
            printf("cycle %d: private %.1f MB, handles %lu, device-local %.1f MB\n", c + 1, pm.PrivateUsage / 1048576.0, handles, local / 1048576.0);
        }
        std::atomic<bool> load_stop{false};
        std::thread load_thr;
        VkQueue lq = VK_NULL_HANDLE;
        VkCommandBuffer lcb[2] = {};
        VkFence lf[2] = {};
        if (load_spv) {   // a second queue kept busy for the whole --loop (async compute of a game)
            vkGetDeviceQueue(g.dev, lqf, 0, &lq);
            const std::vector<uint8_t> code = read_file(load_spv);
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = code.size(), smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
            VkShaderModule sm;
            vk(vkCreateShaderModule(g.dev, &smi, nullptr, &sm), "vkCreateShaderModule (load)");
            VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
            VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pli.pushConstantRangeCount = 1, pli.pPushConstantRanges = &pr;
            VkPipelineLayout pl;
            vk(vkCreatePipelineLayout(g.dev, &pli, nullptr, &pl), "vkCreatePipelineLayout (load)");
            VkSpecializationMapEntry me{0, 0, 4};
            VkSpecializationInfo spi{1, &me, 4, &load_lds};
            VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &spi};
            cpi.layout = pl;
            VkPipeline pipe;
            vk(vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe), "vkCreateComputePipelines (load)");
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = uint64_t(load_groups) * 256 * 4, bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            VkBuffer ob;
            vk(vkCreateBuffer(g.dev, &bi, nullptr, &ob), "vkCreateBuffer (load)");
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(g.dev, ob, &req);
            VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
            ai.allocationSize = req.size, ai.memoryTypeIndex = g.mtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkDeviceMemory om;
            vk(vkAllocateMemory(g.dev, &ai, nullptr, &om), "vkAllocateMemory (load)");
            vk(vkBindBufferMemory(g.dev, ob, om, 0), "vkBindBufferMemory (load)");
            VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            dai.buffer = ob;
            struct { uint64_t a; int32_t it, pad; } pc{vkGetBufferDeviceAddress(g.dev, &dai), load_iters, 0};
            VkCommandPoolCreateInfo lpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            lpi.queueFamilyIndex = lqf;
            VkCommandPool lp;
            vk(vkCreateCommandPool(g.dev, &lpi, nullptr, &lp), "vkCreateCommandPool (load)");
            VkCommandBufferAllocateInfo lai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            lai.commandPool = lp, lai.commandBufferCount = 2;
            vk(vkAllocateCommandBuffers(g.dev, &lai, lcb), "vkAllocateCommandBuffers (load)");
            for (int i = 0; i < 2; ++i) {
                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vk(vkBeginCommandBuffer(lcb[i], &cbi), "vkBeginCommandBuffer (load)");
                vkCmdBindPipeline(lcb[i], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdPushConstants(lcb[i], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                vkCmdDispatch(lcb[i], load_groups, 1, 1);
                vk(vkEndCommandBuffer(lcb[i]), "vkEndCommandBuffer (load)");
                VkFenceCreateInfo lfi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                lfi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
                vk(vkCreateFence(g.dev, &lfi, nullptr, &lf[i]), "vkCreateFence (load)");
            }
            auto sub = [&](int i) {
                vkWaitForFences(g.dev, 1, &lf[i], VK_TRUE, UINT64_MAX);
                vkResetFences(g.dev, 1, &lf[i]);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1, si.pCommandBuffers = &lcb[i];
                vkQueueSubmit(lq, 1, &si, lf[i]);
            };
            LARGE_INTEGER f0, t0, t1;
            QueryPerformanceFrequency(&f0), QueryPerformanceCounter(&t0);
            sub(0);
            vkWaitForFences(g.dev, 1, &lf[0], VK_TRUE, UINT64_MAX);
            QueryPerformanceCounter(&t1);
            printf("load: one dispatch of %d groups (LDS %d floats, %d iterations) alone %.3f ms\n", load_groups, load_lds, load_iters,
                   1000.0 * double(t1.QuadPart - t0.QuadPart) / double(f0.QuadPart));
            load_thr = std::thread([&, sub] {
                for (int i = 0; !load_stop; i ^= 1) sub(i);
                vkWaitForFences(g.dev, 2, lf, VK_TRUE, UINT64_MAX);
            });
            Sleep(200);
        }
        if (loop > 0) {
            for (int i = 0; i < loop; ++i) frame(nf - 1, false, false);
            OsrInfo inf{};
            inf.size = sizeof inf;
            api.v1.GetInfo(ctx, &inf);
            printf("gpu %.3f ms per frame (average of %u): copies + conversion %.3f, input %.3f, network %.3f, output + copy %.3f\n",
                   inf.gpu_ms_average, loop, inf.gpu_ms_parts[0], inf.gpu_ms_parts[1], inf.gpu_ms_parts[2], inf.gpu_ms_parts[3]);
        }
        if (sus_n > 0) {
            VkCommandBuffer cbs[2], cb0 = g.cb;
            VkFence fs[2];
            cai.commandBufferCount = 2;
            vk(vkAllocateCommandBuffers(g.dev, &cai, cbs), "vkAllocateCommandBuffers (sustain)");
            VkFenceCreateInfo sfi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            sfi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            for (VkFence& f : fs) vk(vkCreateFence(g.dev, &sfi, nullptr, &f), "vkCreateFence (sustain)");
            OsrInfo inf{};
            inf.size = sizeof inf;
            double s[3] = {}, pt[3][4] = {};
            uint32_t n2[3] = {};
            LARGE_INTEGER wt[3];
            LONGLONG et[3] = {};
            int ran = 0, rn[3] = {}, cur = 0;
            auto mark = [&](int k) {   // as osr_rt_validate: the runtime sums the frames from 7 recordings ago on
                vk(vkWaitForFences(g.dev, 2, fs, VK_TRUE, 30'000'000'000ull), "vkWaitForFences (sustain)");
                QueryPerformanceCounter(&wt[k]), rn[k] = ran, et[k] = eval_ticks;
                api.v1.GetInfo(ctx, &inf);
                n2[k] = inf.frames > 7 ? inf.frames - 7 : 0;
                s[k] = double(inf.gpu_ms_average) * n2[k];
                for (int i = 0; i < 4; ++i) pt[k][i] = double(inf.gpu_ms_parts[i]) * n2[k];
            };
            auto run = [&](int count) {
                recording = true;
                for (int i = 0; i < count; i += 3, cur ^= 1) {
                    vk(vkWaitForFences(g.dev, 1, &fs[cur], VK_TRUE, 30'000'000'000ull), "vkWaitForFences (sustain)");
                    vk(vkResetFences(g.dev, 1, &fs[cur]), "vkResetFences (sustain)");
                    g.cb = cbs[cur];
                    g.begin();
                    for (int j = 0; j < 3; ++j) frame(nf - 1, false, false);
                    vk(vkEndCommandBuffer(g.cb), "vkEndCommandBuffer (sustain)");
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1, si.pCommandBuffers = &g.cb;
                    vk(vkQueueSubmit(g.q, 1, &si, fs[cur]), "vkQueueSubmit (sustain)");
                    ran += 3;
                }
                recording = false, g.cb = cb0;
            };
            run(sus_w);
            mark(0);
            run(sus_n / 2);
            mark(1);
            run(sus_n - sus_n / 2);
            mark(2);
            auto avg = [&](int a, int b) { return (s[b] - s[a]) / std::max(1u, n2[b] - n2[a]); };
            auto part = [&](int i) { return (pt[2][i] - pt[0][i]) / std::max(1u, n2[2] - n2[0]); };
            const double per = 1000.0 / double(qpf.QuadPart) / std::max(1, rn[2] - rn[0]);
            printf("sustain %.4f ms per frame (%u frames after %d warm-up; halves %.4f / %.4f): copies %.4f, input %.4f, network %.4f, output %.4f\n",
                   avg(0, 2), n2[2] - n2[0], sus_w, avg(0, 1), avg(1, 2), part(0), part(1), part(2), part(3));
            printf("wall %.4f ms per frame (%d frames), Evaluate %.1f us of CPU\n", double(wt[2].QuadPart - wt[0].QuadPart) * per, rn[2] - rn[0],
                   double(et[2] - et[0]) * per * 1000);
            frame(nf - 1, false, true);
            for (VkFence f : fs) vkDestroyFence(g.dev, f, nullptr);
        }
        if (load_thr.joinable()) load_stop = true, load_thr.join();
        vkDeviceWaitIdle(g.dev);
        api.v1.Destroy(ctx);
        printf("ok, %d frames\n", nf);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
