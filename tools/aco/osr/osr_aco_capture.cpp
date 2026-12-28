// SPDX-License-Identifier: GPL-3.0-or-later
// Compiles one OpenSR compute SPIR-V with Mesa's RADV (null winsys, ACO) for the family in RADV_FORCE_FAMILY, with
// the pipeline layout OpenSR's Vulkan compiler uses (runtime/src/vkc.cpp): one 256-byte push range and no set, or for
// the *_v kernels set 0 = 16 sampled images (binding 0) + 2 storage images (binding 1); subgroup size 32 with full
// subgroups. The patched RADV (NR_RECORD_OUT) writes <prefix>.code and <prefix>.txt; osr_record.py makes the record.
//
//   osr_aco_capture <vulkan_radeon.dll> <shader.spv> <out prefix> [views]
//
// No GPU is touched: RADV's null winsys only compiles.
#include <vulkan/vulkan.h>
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { std::fprintf(stderr, "%s: VkResult %d\n", what, int(r)); std::exit(1); }
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <vulkan_radeon.dll> <shader.spv> <out prefix> [views]\n", argv[0]); return 2; }
    const bool views = argc > 4 && !strcmp(argv[4], "views");
    std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    const size_t bytes = size_t(in.tellg());
    std::vector<uint32_t> spv(bytes / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(spv.data()), std::streamsize(bytes));
    if (bytes % 4 || spv.size() < 5 || spv[0] != 0x07230203) { std::fprintf(stderr, "not SPIR-V\n"); return 2; }

    HMODULE icd = LoadLibraryA(argv[1]);
    if (!icd) { std::fprintf(stderr, "cannot load %s\n", argv[1]); return 2; }
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(icd, "vk_icdGetInstanceProcAddr"));
    if (auto negotiate = reinterpret_cast<VkResult(VKAPI_PTR*)(uint32_t*)>(GetProcAddress(icd, "vk_icdNegotiateLoaderICDInterfaceVersion"))) {
        uint32_t v = 5;
        negotiate(&v);
    }
    if (!gipa) { std::fprintf(stderr, "no vk_icdGetInstanceProcAddr\n"); return 2; }
#define IFN(name) auto name = reinterpret_cast<PFN_##name>(gipa(instance, #name))
    VkInstance instance = VK_NULL_HANDLE;
    IFN(vkCreateInstance);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "osr-aco-capture";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ii.pApplicationInfo = &app;
    check(vkCreateInstance(&ii, nullptr, &instance), "vkCreateInstance");
    IFN(vkEnumeratePhysicalDevices);
    IFN(vkCreateDevice);
    IFN(vkGetDeviceProcAddr);
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate");
    if (!count) { std::fprintf(stderr, "no RADV device (RADV_FORCE_FAMILY set?)\n"); return 1; }
    std::vector<VkPhysicalDevice> pds(count);
    check(vkEnumeratePhysicalDevices(instance, &count, pds.data()), "enumerate");

    // the features vkc.cpp enables or requires (the driver's ELF is made on such a device)
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wx{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    wx.workgroupMemoryExplicitLayout = wx.workgroupMemoryExplicitLayout8BitAccess = wx.workgroupMemoryExplicitLayout16BitAccess =
        wx.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
    VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT, &wx};
    f8.shaderFloat8 = f8.shaderFloat8CooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f8};
    coop.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &coop};
    f13.subgroupSizeControl = f13.computeFullSubgroups = f13.maintenance4 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.shaderFloat16 = f12.shaderInt8 = f12.storageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    f12.vulkanMemoryModel = f12.vulkanMemoryModelDeviceScope = f12.bufferDeviceAddress = VK_TRUE;
    f12.shaderSubgroupExtendedTypes = f12.scalarBlockLayout = f12.shaderBufferInt64Atomics = VK_TRUE;
    f12.descriptorBindingPartiallyBound = f12.runtimeDescriptorArray = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    f11.storageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    feats.features.shaderInt16 = feats.features.shaderInt64 = feats.features.shaderFloat64 = VK_TRUE;
    feats.features.shaderStorageImageWriteWithoutFormat = feats.features.shaderStorageImageReadWithoutFormat = VK_TRUE;
    const char* ext[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME,
                         VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME};
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueCount = 1, qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feats};
    di.queueCreateInfoCount = 1, di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = 3, di.ppEnabledExtensionNames = ext;
    VkDevice device{};
    check(vkCreateDevice(pds[0], &di, nullptr, &device), "vkCreateDevice");
#define DFN(name) auto name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name))
    DFN(vkCreateDescriptorSetLayout); DFN(vkCreatePipelineLayout); DFN(vkCreateShaderModule); DFN(vkCreateComputePipelines);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = 1, pli.pPushConstantRanges = &pcr;
    VkDescriptorSetLayout dsl{};
    if (views) {
        VkDescriptorSetLayoutBinding db[2] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16, VK_SHADER_STAGE_COMPUTE_BIT},
                                              {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2, VK_SHADER_STAGE_COMPUTE_BIT}};
        VkDescriptorBindingFlags fl[2] = {VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT};
        VkDescriptorSetLayoutBindingFlagsCreateInfo fi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        fi.bindingCount = 2, fi.pBindingFlags = fl;
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &fi};
        li.bindingCount = 2, li.pBindings = db;
        check(vkCreateDescriptorSetLayout(device, &li, nullptr, &dsl), "set layout");
        pli.setLayoutCount = 1, pli.pSetLayouts = &dsl;
    }
    VkPipelineLayout layout{};
    check(vkCreatePipelineLayout(device, &pli, nullptr, &layout), "pipeline layout");
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = bytes, smi.pCode = spv.data();
    VkShaderModule module{};
    check(vkCreateShaderModule(device, &smi, nullptr, &module), "shader module");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    req.requiredSubgroupSize = 32;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &req};
    cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, cpi.stage.module = module, cpi.stage.pName = "main";
    cpi.layout = layout;
    SetEnvironmentVariableA("NR_RECORD_OUT", argv[3]);
    _putenv_s("NR_RECORD_OUT", argv[3]);
    VkPipeline pipeline{};
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline), "compute pipeline");
    std::fprintf(stderr, "compiled %s\n", argv[2]);
    std::fflush(stderr);
    ExitProcess(0);
}
