// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>

#include "common/common_types.h"
#include "common/logging.h"

#include "video_core/host_shaders/fxaa_frag_spv.h"
#include "video_core/host_shaders/fxaa_vert_spv.h"
#include "video_core/renderer_vulkan/present/fxaa.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

FXAA::FXAA(const Device& device, MemoryAllocator& allocator, size_t image_count, VkExtent2D extent)
    : m_extent(extent)
    , m_image_count(u32(image_count))
    , m_allocator(&allocator)
{
    LOG_INFO(Render_Vulkan, "FXAA {}x{} ({} images): made", m_extent.width, m_extent.height,
             m_image_count);
    CreateImages(device, allocator);
    CreateRenderPasses(device);
    CreateSampler(device);
    CreateShaders(device);
    CreateDescriptorPool(device);
    CreateDescriptorSetLayouts(device);
    CreateDescriptorSets(device);
    CreatePipelineLayouts(device);
    CreatePipelines(device);
}

FXAA::~FXAA() = default;

// DUFOLIUM_TEST_FXAA_ONE_TARGET=1 (a test, restart): one output image instead of one per
// swapchain image, made at the first FXAA draw instead of with the pass (a layer whose frames
// arrive anti-aliased or upscaled never draws FXAA and then holds no image). Each frame's FXAA draw and the draw that samples its output are recorded in
// order in the same command stream, so a later frame only writes the image after the earlier
// frame's commands that read it. The descriptor sets stay one per swapchain image: a set may
// not be updated while a pending command buffer uses it.
bool FXAA::OneTarget() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_FXAA_ONE_TARGET");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan,
                     "FXAA: one output image for all swapchain images "
                     "(DUFOLIUM_TEST_FXAA_ONE_TARGET, a test)");
        }
        return on;
    }();
    return enabled;
}

void FXAA::CreateImages(const Device& device, MemoryAllocator& allocator) {
    for (u32 i = 0; i < m_image_count; i++) {
        Image& image = m_dynamic_images.emplace_back();
        if (OneTarget()) {
            continue; // made by Draw
        }
        image.image = CreateWrappedImage(allocator, m_extent, VK_FORMAT_R16G16B16A16_SFLOAT);
        image.image_view = CreateWrappedImageView(device, image.image, VK_FORMAT_R16G16B16A16_SFLOAT);
    }
}

void FXAA::CreateRenderPasses(const Device& device) {
    m_renderpass = CreateWrappedRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT);

    for (auto& image : m_dynamic_images) {
        if (!image.image) {
            continue;
        }
        image.framebuffer =
            CreateWrappedFramebuffer(device, m_renderpass, image.image_view, m_extent);
    }
}

void FXAA::CreateSampler(const Device& device) {
    m_sampler = CreateWrappedSampler(device);
}

void FXAA::CreateShaders(const Device& device) {
    m_vertex_shader = CreateWrappedShaderModule(device, FXAA_VERT_SPV);
    m_fragment_shader = CreateWrappedShaderModule(device, FXAA_FRAG_SPV);
}

void FXAA::CreateDescriptorPool(const Device& device) {
    // 2 descriptors, 1 descriptor set per image
    m_descriptor_pool = CreateWrappedDescriptorPool(device, 2 * m_image_count, m_image_count);
}

void FXAA::CreateDescriptorSetLayouts(const Device& device) {
    m_descriptor_set_layout =
        CreateWrappedDescriptorSetLayout(device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
}

void FXAA::CreateDescriptorSets(const Device& device) {
    VkDescriptorSetLayout layout = *m_descriptor_set_layout;

    for (auto& images : m_dynamic_images) {
        images.descriptor_sets = CreateWrappedDescriptorSets(m_descriptor_pool, {layout});
    }
}

void FXAA::CreatePipelineLayouts(const Device& device) {
    m_pipeline_layout = CreateWrappedPipelineLayout(device, m_descriptor_set_layout);
}

void FXAA::CreatePipelines(const Device& device) {
    m_pipeline = CreateWrappedPipeline(device, m_renderpass, m_pipeline_layout,
                                       std::tie(m_vertex_shader, m_fragment_shader));
}

void FXAA::UpdateDescriptorSets(const Device& device, VkImageView image_view, size_t image_index) {
    Image& image = m_dynamic_images[image_index];
    std::vector<VkDescriptorImageInfo> image_infos;
    std::vector<VkWriteDescriptorSet> updates;
    image_infos.reserve(2);

    updates.push_back(CreateWriteDescriptorSet(image_infos, *m_sampler, image_view, image.descriptor_sets[0], 0));
    updates.push_back(CreateWriteDescriptorSet(image_infos, *m_sampler, image_view, image.descriptor_sets[0], 1));

    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FXAA::UploadImages(const Device& device, Scheduler& scheduler) {
    if (m_images_ready) {
        return;
    }

    scheduler.Record([&](vk::CommandBuffer cmdbuf) {
        for (auto& image : m_dynamic_images) {
            if (image.image) {
                ClearColorImage(cmdbuf, *image.image);
            }
        }
    });
    scheduler.Finish();

    m_images_ready = true;
}

void FXAA::Draw(const Device& device, Scheduler& scheduler, size_t image_index, VkImage* inout_image, VkImageView* inout_image_view) {
    if (Image& target = m_dynamic_images[0]; OneTarget() && !target.image) {
        target.image =
            CreateWrappedImage(*m_allocator, m_extent, VK_FORMAT_R16G16B16A16_SFLOAT);
        target.image_view =
            CreateWrappedImageView(device, target.image, VK_FORMAT_R16G16B16A16_SFLOAT);
        target.framebuffer =
            CreateWrappedFramebuffer(device, m_renderpass, target.image_view, m_extent);
        m_images_ready = false;
        LOG_INFO(Render_Vulkan, "FXAA {}x{}: target made at the first draw", m_extent.width,
                 m_extent.height);
    }
    const Image& image{m_dynamic_images[OneTarget() ? 0 : image_index]};
    const VkImage input_image{*inout_image};
    const VkImage output_image{*image.image};
    const VkDescriptorSet descriptor_set{m_dynamic_images[image_index].descriptor_sets[0]};
    const VkFramebuffer framebuffer{*image.framebuffer};
    const VkRenderPass renderpass{*m_renderpass};
    const VkPipeline pipeline{*m_pipeline};
    const VkPipelineLayout layout{*m_pipeline_layout};
    const VkExtent2D extent{m_extent};

    // Log only: which FXAA instances (one per presented layer) ever draw. One that never does
    // holds its images for nothing.
    if (++m_draws == 1 || m_draws % 3600 == 0) {
        LOG_INFO(Render_Vulkan, "FXAA {}x{} ({} images): draw {}", m_extent.width,
                 m_extent.height, m_image_count, m_draws);
    }
    UploadImages(device, scheduler);
    UpdateDescriptorSets(device, *inout_image_view, image_index);

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        TransitionImageLayout(cmdbuf, input_image, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImageLayout(cmdbuf, output_image, VK_IMAGE_LAYOUT_GENERAL);
        BeginRenderPass(cmdbuf, renderpass, framebuffer, extent);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, descriptor_set, {});
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();
        TransitionImageLayout(cmdbuf, output_image, VK_IMAGE_LAYOUT_GENERAL);
    });

    *inout_image = *image.image;
    *inout_image_view = *image.image_view;
}

} // namespace Vulkan
