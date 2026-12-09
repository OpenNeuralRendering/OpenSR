// SPDX-License-Identifier: GPL-3.0-or-later
// Copied from OpenFG runtime/src/gpu.hpp (ours, commit d6d22ad). The kernels on the host's D3D12 device. As OpenRR (OpenNR-Denoiser, ours, commit 3d36ea5,
// gpu/include/opennr_rr/d3d12.hpp + gpu/src/d3d12.cpp, docs/FASE10-D3D12-RUNTIME.md): the pipeline ELF the AMD
// Vulkan driver builds for our SPIR-V goes to the AMD D3D12 driver (IAmdExtD3DDevice5::CreateComputePipelineFromElf)
// with the push constants moved to root constants; buffers are reached by GPU virtual address, no descriptor heap.
// Trimmed here: no image views, no sampler table, no indirect dispatch.
#pragma once
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12CommandAllocator;
struct ID3D12GraphicsCommandList;
struct ID3D12Fence;
struct ID3D12RootSignature;
struct ID3D12QueryHeap;
struct ID3D12Resource;
struct ID3D12DescriptorHeap;
struct IUnknown;

namespace osr {

struct Buffer {
    void* res = nullptr;   // ID3D12Resource*; with the Vulkan executor its VkBuf (vkexec.cpp)
    uint64_t addr = 0;
    uint64_t size = 0;
    void* map = nullptr;   // upload buffers: persistently mapped
};

struct Kernel {
    void* pso = nullptr;   // ID3D12PipelineState*
    std::string name;
    bool views = false;    // name ends in "_v": set 0 = the views of the bound recording (root constant 61)
    bool pad = false;      // RX 6000 set: push block from byte 16, push dwords 0..2 unread (OSR_PC0)
    bool aco = false;      // ACO machine code (aco_pal.hpp): push dwords 0..60 in root constants 0..60, in order
    std::string compiler;  // for the log when ACO was asked for: "ACO <record>" or "LLPC (<why>)"; empty otherwise
};

// Kernels named *_v read set 0: kViewSrvs sampled images (binding 0), then 2 storage images (binding 1), 32 bytes a
// descriptor, the layout of OpenRR's d3d_ kernels (OpenNR-Denoiser gpu/src/vk.cpp d3d_layout_, ours). *_tv / *_tbv
// (OSR_OPTION_HISTORY_TEX): kViews - kViewSrvs storage images and a linear clamp sampler at binding 2.
constexpr uint32_t kViewSrvs = 16, kViews = kViewSrvs + 8;
inline bool ends(const std::string& s, const char* e) { const size_t n = strlen(e); return s.size() > n && !s.compare(s.size() - n, n, e); }
inline bool tex_kernel(const std::string& stem) { return ends(stem, "_tv") || ends(stem, "_tbv"); }
inline bool views_kernel(const std::string& stem) { return ends(stem, "_v") || tex_kernel(stem); }

// A Vulkan device on the same adapter that only compiles: SPIR-V -> the driver's pipeline ELF.
class VkCompiler {
public:
    VkCompiler();
    ~VkCompiler();
    bool init(const uint8_t luid[8], std::string& err);
    std::vector<uint8_t> pipeline_elf(const std::string& spv_path, uint32_t subgroup);
    std::string name, driver_info;
    uint32_t driver_version = 0;
    bool coopmat = false;
    bool fp8 = false;   // VK_EXT_shader_float8 with E4M3 cooperative matrices (RDNA4)
    uint32_t cus = 0;   // compute units (vk_compute_units), 0 unknown

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// The ELF cache of an adapter, keyed by the D3D12 driver (DXGI adapter ids + UMD version) so that a warm cache needs
// no Vulkan device: the Vulkan compiler is only made when an ELF is missing.
struct AdapterInfo {
    bool ok = false;
    uint32_t vendor = 0;
    std::string name;
    std::wstring cache;   // empty: no cache
};
AdapterInfo adapter_info(const void* luid, const std::wstring& cache_base);
// Compute units of the Vulkan device with this LUID, asked with an instance only (no device): false when Vulkan has
// no such device; n = 0 when the driver does not say (no VK_AMD_shader_core_properties)
bool vk_compute_units(const uint8_t luid[8], uint32_t& n);
std::vector<uint8_t> cached_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup);   // empty: absent
void store_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup, const std::vector<uint8_t>& elf);

constexpr uint32_t kRootDwords = 62;
constexpr uint32_t kMaxPushBytes = 61 * 4;
std::vector<uint8_t> patch_elf(const std::vector<uint8_t>& vk_elf);
void elf_threads(const std::vector<uint8_t>& elf, uint32_t t[3]);
// EF_AMDGPU_MACH of the driver's pipeline ELF (0x48 gfx1200, 0x4e gfx1201); 0 when it is not an AMDGPU ELF
uint32_t elf_mach(const std::vector<uint8_t>& elf);
// Carrier root signature creation bypassing D3D12 device wrappers (ported from OpenRR gpu/src/d3d12.cpp).
bool create_carrier_root_signature(ID3D12Device* dev, uint32_t dwords, ID3D12RootSignature** out_rs, std::string* err = nullptr);

// RX 6000 (and OSR_VK_EXEC=1): the kernels on a Vulkan device of the game's adapter instead of ELFs in D3D12 PSOs
// (vkexec.cpp). Buffers the game's list copies into or out of are D3D12 shared resources imported into Vulkan; a
// frame's Vulkan commands run between the halves of the game's list, cut at the hand-over (split.cpp): the game's
// queue signals a shared fence, Vulkan waits for it, runs the network and signals another that the queue waits for.
class VkExec {
public:
    VkExec();
    ~VkExec();
    // cache: the adapter's ELF cache folder, where the Vulkan pipeline cache is kept (empty: none)
    bool init(ID3D12Device* dev, const std::wstring& cache, std::string& err);
    std::string name, driver_info;
    bool coopmat = false, fp8 = false;   // cooperative matrices, and on FP8 (the GPU family when there is no driver ELF)
    bool vkd3d = false;                  // vkd3d-proton's own Vulkan device through its interop (Proton)
    std::string note;                    // a choice worth a line in the log
    // the Win32 handle types the D3D12 fences / buffers were imported as (D3D12's own, or opaque under Wine)
    const char* fence_handles = "D3D12 fence";
    const char* buffer_handles = "no shared buffer yet";
    uint32_t hits = 0, misses = 0;   // pipelines from the pipeline cache / built
    uint64_t frequency = 1;   // timestamp ticks per second
    Buffer create(uint64_t size, bool shared);
    Buffer create_upload(uint64_t size);
    void free(Buffer& b);   // freed once kSlots + 2 more recordings began (as D3dGpu::bury)
    void upload(const Buffer& b, const void* src, uint64_t size, uint64_t off);
    void download(const Buffer& b, void* dst, uint64_t size, uint64_t off);
    Kernel load(const std::string& spv_path, uint32_t subgroup, bool pad);
    void free(Kernel& k);
    void begin(uint32_t slot);   // a frame's recording into the slot's command buffer
    void begin_own();
    void submit_own();           // submits and waits
    void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz);
    void barrier();
    bool stamp(uint32_t query);  // false when nothing is being recorded
    bool read_stamps(uint32_t first, std::vector<uint64_t>& ts);
    // the list's state is known (its Reset was seen) and it may be cut; throws when the cut is off for good
    bool can_cut(ID3D12GraphicsCommandList* cl, std::string& why);
    // ends the frame's recording and cuts cl here: its Vulkan commands run when the game executes the list
    void handover(ID3D12GraphicsCommandList* cl);
    static ID3D12Resource* d3d(const Buffer& b);   // the D3D12 side of a shared buffer, null for the others

private:
    void init_vkd3d();
    void init_device();
    void init_common(const std::wstring& cache);
    void init_fences();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

class D3dGpu {
public:
    static constexpr uint32_t kSlots = 8;          // recordings in flight (upload ring, timestamps)
    static constexpr uint32_t kSlotQueries = 64;

    ~D3dGpu();
    // *compiler is made (on the device's adapter) the first time an ELF is not in the cache
    bool init(ID3D12Device* dev, std::unique_ptr<VkCompiler>* compiler, const std::wstring& cache, std::string& err);
    std::vector<uint8_t> elf_of(const std::string& spv_path, uint32_t subgroup);   // from the cache, else compiled
    bool elf_cached(const std::string& spv_path, uint32_t subgroup) const;          // in the cache (no compile)
    VkCompiler& compiler();                                                         // the Vulkan device, made if missing
    ID3D12Device* d3d() const { return dev_; }
    uint64_t timestamp_frequency() const { return ts_freq_; }
    uint32_t cache_hits() const { return vx_ ? vx_->hits : hits_; }
    uint32_t cache_misses() const { return vx_ ? vx_->misses : misses_; }
    // compute units of the adapter, 0 unknown: once per adapter in the process, kept in the ELF cache
    uint32_t compute_units();

    // recording into cl until unbind() (ring slot for uploads and timestamps)
    void bind(ID3D12GraphicsCommandList* cl, uint32_t slot);
    void unbind();
    ID3D12GraphicsCommandList* list() const { return cl_; }
    bool read_stamps(uint32_t slot, std::vector<uint64_t>& ts);
    // a list of its own (create-time work, tests): begin_own(), recording, submit_own() waits
    void begin_own();
    void submit_own();

    // shared: the game's list copies into or out of it (with the Vulkan executor a D3D12 shared resource)
    Buffer create(uint64_t size, bool shared = false);
    Buffer create_tex(uint32_t w, uint32_t h, uint32_t dxgi_format);   // 2D, UAV, in COMMON (res only, no address)
    void move(const Buffer& t, uint32_t& state, uint32_t want);   // a texture to `want` in the bound list (state: where it is)
    Buffer create_upload(uint64_t size);   // CPU-written, read by the kernels through its address (parameter rings)
    void destroy(Buffer& b);
    void upload(const Buffer& b, const void* src, uint64_t size, uint64_t off = 0);   // own list, waits
    void download(const Buffer& b, void* dst, uint64_t size, uint64_t off = 0);       // own list, waits
    Kernel load(const std::string& spv_path, uint32_t subgroup = 0);
    void destroy(Kernel& k);
    void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void barrier();   // UAV barrier (all buffers)
    void stamp();
    uint32_t queries() const { return nquery_; }

    // texture (subresource 0, box from (x0, y0)) -> buffer at off, rows `pitch` bytes apart (multiple of 256);
    // the texture goes to COPY_SOURCE and back to `state`
    void copy_texture_to_buffer(ID3D12Resource* tex, uint32_t state, const Buffer& dst, uint64_t off, uint32_t pitch, uint32_t w,
                                uint32_t h, uint32_t x0 = 0, uint32_t y0 = 0);
    // Views of textures for the *_v kernels, in the bound recording's slot of a shader-visible heap (as OpenRR's
    // D3dDevice::srv / uav). init_views makes the heap: false when the descriptor size is not the 32 bytes the ELFs
    // assume or the heap's CPU handle is not plain memory (ReShade's add-on hooks): the copy path stays.
    bool init_views(std::string& why);
    bool views() const { return heap_ != nullptr; }
    void srv(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format);
    void uav(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format);   // index kViewSrvs or kViewSrvs + 1

    // buffer rows `pitch` apart -> texture (0, 0) w x h, the texture to COPY_DEST and back
    void copy_buffer_to_texture(const Buffer& src, uint32_t pitch, ID3D12Resource* tex, uint32_t state, uint32_t w, uint32_t h,
                                uint32_t x0 = 0, uint32_t y0 = 0);

    // the Vulkan executor (RX 6000, OSR_VK_EXEC=1): made after init, checked on osr_pack (Vulkan alone, then a D3D12 ->
    // Vulkan -> D3D12 round trip through a cut of the own list), every stage logged before it runs
    bool init_vk(const std::string& pack_spv, std::function<void(const char*)> log, std::string& err);
    bool vk() const { return vx_ != nullptr; }
    bool amd_ext() const { return ext_ != nullptr; }   // the AMD D3D12 driver extension (ELF PSOs)
    // the GPU family from the Vulkan executor's device, for drivers without pipeline ELFs (RADV): 4 with FP8 matrices,
    // 3 with matrices, else 2
    int vk_family() const { return vx_->fp8 ? 4 : vx_->coopmat ? 3 : 2; }
    const void* key() const { return vx_ ? static_cast<const void*>(vx_.get()) : dev_; }   // buffers are of this device
    bool can_cut(ID3D12GraphicsCommandList* cl, std::string& why) { return !vx_ || vx_->can_cut(cl, why); }
    void handover();   // the Vulkan executor: the frame's kernels end here, the list is cut; D3D12: nothing

private:
    void wait_own();
    void bury(IUnknown* u);
    std::string vk_check(const std::string& pack_spv, bool cut);
    std::string rs_check(const std::string& pack_spv);

    ID3D12Device* dev_ = nullptr;
    void* ext_ = nullptr;   // IAmdExtD3DDevice5
    std::unique_ptr<VkCompiler>* compiler_ = nullptr;
    std::wstring cache_;
    ID3D12RootSignature* rs_ = nullptr;
    ID3D12CommandQueue* q_ = nullptr;
    ID3D12CommandAllocator* ca_ = nullptr;
    ID3D12GraphicsCommandList* own_ = nullptr;
    ID3D12Fence* fence_ = nullptr;
    uint64_t fv_ = 0;
    ID3D12QueryHeap* qh_ = nullptr;
    ID3D12Resource* qrb_ = nullptr;
    uint64_t ts_freq_ = 1;
    ID3D12GraphicsCommandList* cl_ = nullptr;
    uint32_t slot_ = 0, nquery_ = 0;
    ID3D12DescriptorHeap* heap_ = nullptr;
    uint64_t heap_cpu_ = 0, heap_gpu_ = 0;
    uint32_t desc_lo_ = 0;   // root constant 61 of the *_v kernels in the bound recording
    bool dirty_ = false;
    const Kernel* bound_ = nullptr;
    std::mutex own_m_;
    uint32_t hits_ = 0, misses_ = 0;
    std::vector<std::pair<uint64_t, IUnknown*>> grave_;
    uint64_t binds_ = 0;
    int rs_pso_ = -1;   // the PSOs carry our root signature (load, rs_check): -1 not decided yet
    std::unique_ptr<VkExec> vx_;
    std::function<void(const char*)> log_;
};

}  // namespace osr
