//! A kernel's machine code as the driver compiles it (`kbench isa NAME [CONSTANT=VALUE ...]`):
//! the WGSL through naga to SPIR-V as wgpu-hal writes it for the engine (bounds checks off, as
//! `Gpu::kernel` asks; workgroup memory zeroed by the driver), a compute pipeline on a device of
//! its own, and VK_AMD_shader_info's disassembly on stdout and the registers it uses on stderr.
//! The driver adds, multiplies and fuses as it sees fit (it reorders products and sums and makes
//! multiply-adds of them); a rewrite keeps a kernel's bits only by doing what its machine code
//! does, which this shows (results/qwen-kernels.md, the fourteenth pass).
use ash::vk;
use keyhole_engine::qwen4_kernels as k;
use std::collections::HashMap;

/// The kernels by name, or a file of WGSL.
fn source(name: &str) -> String {
    match name {
        "delta" => k::delta(),
        "delta_runs" => k::delta_runs(),
        "conv" => k::conv(),
        "swiglu" => k::swiglu(),
        "after_moe" => k::after_moe(),
        "after_mixer" => k::after_mixer(),
        "after_moe_2048" => k::after_moe_at(2048).expect("written out at 2,048"),
        "after_mixer_2048" => k::after_mixer_at(2048).expect("written out at 2,048"),
        "pick" => k::pick(),
        path => std::fs::read_to_string(path).unwrap_or_else(|_| panic!("{path}: no kernel of that name and no such file")),
    }
}

pub fn isa(args: &[String]) {
    let src = source(args.first().map_or("delta", |s| s.as_str()));
    let constants: HashMap<String, f64> = args.iter().skip(1).filter_map(|a| a.split_once('=')).map(|(k, v)| (k.to_string(), v.parse().expect("a number"))).collect();
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("a valid module");
    let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, &constants).expect("the constants");
    use naga::proc::BoundsCheckPolicy::Unchecked;
    let options = naga::back::spv::Options {
        lang_version: (1, 0),
        flags: naga::back::spv::WriterFlags::LABEL_VARYINGS | naga::back::spv::WriterFlags::FORCE_POINT_SIZE,
        bounds_check_policies: naga::proc::BoundsCheckPolicies { index: Unchecked, buffer: Unchecked, image_load: Unchecked, binding_array: Unchecked },
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Native,
        ..Default::default()
    };
    let stage = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&stage)).expect("SPIR-V");
    let bindings: Vec<vk::DescriptorSetLayoutBinding> = module
        .global_variables
        .iter()
        .filter_map(|(_, var)| {
            let kind = match var.space {
                naga::AddressSpace::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                naga::AddressSpace::Storage { .. } => vk::DescriptorType::STORAGE_BUFFER,
                _ => return None,
            };
            var.binding.as_ref().map(|b| vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(kind).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
        })
        .collect();
    // Safety: plain Vulkan calls on objects made here and used in order; nothing is freed while in use.
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).expect("an instance");
        let physical = instance.enumerate_physical_devices().expect("devices").into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).expect("a discrete GPU");
        let extensions = [ash::amd::shader_info::NAME.as_ptr()];
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let mut zeroed = vk::PhysicalDeviceVulkan13Features::default().shader_zero_initialize_workgroup_memory(true);
        let device = instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut zeroed), None).expect("a device with VK_AMD_shader_info");
        let shader = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("a shader module");
        let sets = [device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).expect("a set's layout")];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).expect("a pipeline's layout");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
        let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).expect("a pipeline")[0];
        let amd = ash::amd::shader_info::Device::new(&instance, &device);
        let text = amd.get_shader_info_disassembly(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the disassembly");
        println!("{}", String::from_utf8_lossy(&text).trim_end_matches('\0'));
        let s = amd.get_shader_info_statistics(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the statistics");
        let r = s.resource_usage;
        eprintln!("{} VGPRs, {} SGPRs, {} bytes of workgroup memory, {} of scratch a thread", r.num_used_vgprs, r.num_used_sgprs, r.lds_usage_size_in_bytes, r.scratch_mem_usage_in_bytes);
    }
}
