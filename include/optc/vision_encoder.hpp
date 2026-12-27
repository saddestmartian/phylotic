#pragma once
// Track D4 — Pure C++20 Vision Encoder Interface (`vision_encoder.hpp`)
// ZERO CUDA headers! Safe for pure-C++20 runner, HTTP server, and SDK headers.

#include "image_preprocess.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace optc {

#ifndef OPTC_IVISION_ENCODER_DEFINED
#define OPTC_IVISION_ENCODER_DEFINED

struct VisionEncodeOutput {
    void*                d_embeds = nullptr;   // Device BF16 [total_vis_tokens, text_hidden_size] (owned by encoder scratch)
    int32_t              total_vis_tokens = 0;
    int32_t              text_hidden_size = 0;
    std::vector<int32_t> tokens_per_image;     // Visual token count per input image
    std::vector<int32_t> grid_thw;             // Flat [T0, H0, W0, T1, H1, W1, ...] (length = 3 * num_images)
};

class IVisionEncoder {
public:
    virtual ~IVisionEncoder() = default;

    virtual VisionArch  arch() const noexcept = 0;
    virtual const char* arch_name() const noexcept = 0;
    virtual int32_t     text_hidden_size() const noexcept = 0;
    virtual int32_t     max_images_per_request() const noexcept = 0;

    // Decodes, preprocesses, and encodes a batch of 1..max_images_per_request() images on `cuda_stream`
    // (an opaque `cudaStream_t`, or nullptr for default stream), producing BF16 device embeddings
    // `[total_vis_tokens, text_hidden_size]` in `out.d_embeds`.
    virtual bool encode_images(
        const std::vector<ImageInput>& images,
        void* cuda_stream,
        VisionEncodeOutput& out,
        std::string& err_out) = 0;
};

#endif // OPTC_IVISION_ENCODER_DEFINED

// Factory implemented in `src/vision/vision_encoder.cu` (Blackwell sm_120a CUDA ViT encoder).
// Fails closed if the `.jane` vision section is invalid or `text_hidden_size` != `expected_text_hidden_size`
// (pass `expected_text_hidden_size <= 0` to accept the section's declared `text_hidden_size`).
std::unique_ptr<IVisionEncoder> create_cuda_vision_encoder(
    const std::string& vision_jane_path,
    int32_t expected_text_hidden_size,
    std::string& err_out);

} // namespace optc
