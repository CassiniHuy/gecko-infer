// The original codes are from Armen Aghajanyan from facebook, from paper
// Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning
// Then I use Chatgpt-o3-mini-high to transform the code into this batched version.
// https://arxiv.org/abs/2012.13255

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

// New batched kernel: each thread computes one butterfly on one row.
// B is the batch size, D is the number of elements per transform (must be power of 2).
template <typename scalar_t>
__global__ void FastWalshHadamardKernel_Batch(const int stride, const int D, const int B, const scalar_t* in, scalar_t* out) {
    const int halfD = D / 2; // number of butterfly operations per row (always D/2)
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= B * halfD) return;
    
    // Determine which batch element and which butterfly index (local to that row)
    int batch = idx / halfD;
    int idx_in_batch = idx % halfD;
    int offset = batch * D;
    int elemIdx = (idx_in_batch / stride) * (2 * stride) + (idx_in_batch % stride) + offset;
    
    scalar_t a = in[elemIdx];
    scalar_t b = in[elemIdx + stride];
    out[elemIdx] = a + b;
    out[elemIdx + stride] = a - b;
}

// Kernel to multiply all elements by a scalar.
template <typename scalar_t>
__global__ void FastWalshHadamardSubKernel(const scalar_t scalar, scalar_t* out, const int total) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= total) return;
    out[idx] *= scalar;
}

void fast_walsh_hadamard_transform_cuda_kernel(const int B, const int D, torch::Tensor in, torch::Tensor out, bool normalize) {
    const int halfD = D / 2;
    // Total threads per stage = (number of rows) * (D/2)
    const int total_threads = B * halfD;
    const int block = 256;
    const int grid = (total_threads + block - 1) / block;
    float normalizer = 1.0f;
    const float sqrt2inv = 0.70710678118654746f;
    
    // The algorithm runs for log2(D) stages. In each stage, the "stride" halves.
    int stride = halfD;
    while (stride >= 1) {
      if (stride == halfD) {
          AT_DISPATCH_FLOATING_TYPES(in.scalar_type(), "fast_walsh_hadamard_transform_in", ([&] {
              FastWalshHadamardKernel_Batch<scalar_t><<<grid, block>>>(stride, D, B, in.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
          }));
      } else {
          AT_DISPATCH_FLOATING_TYPES(in.scalar_type(), "fast_walsh_hadamard_transform_out", ([&] {
              FastWalshHadamardKernel_Batch<scalar_t><<<grid, block>>>(stride, D, B, out.data_ptr<scalar_t>(), out.data_ptr<scalar_t>());
          }));
      }
      stride /= 2;
      normalizer *= sqrt2inv;
    }
    if (normalize) {
      const int total_elements = B * D;
      const int block2 = 256;
      const int grid2 = (total_elements + block2 - 1) / block2;
      AT_DISPATCH_FLOATING_TYPES(in.scalar_type(), "fast_walsh_hadamard_transform_final", ([&] {
          FastWalshHadamardSubKernel<scalar_t><<<grid2, block2>>>(normalizer, out.data_ptr<scalar_t>(), total_elements);
      }));
    }
}
