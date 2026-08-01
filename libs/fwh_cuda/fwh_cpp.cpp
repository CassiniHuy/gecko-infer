// The codes are from Armen Aghajanyan from a facebook's paper
// Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning
// https://arxiv.org/abs/2012.13255
// Then I use Chatgpt-o3-mini-high to transform the code into this batched version.



#include <torch/extension.h>
#include <vector>

// CUDA forward declaration:
// Now we pass batch size (B) and transform dimension (D)
void fast_walsh_hadamard_transform_cuda_kernel(const int B, const int D, torch::Tensor in, torch::Tensor out, bool normalize);

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
  CHECK_CUDA(x);       \
  CHECK_CONTIGUOUS(x)

torch::Tensor fast_walsh_hadamard_transform(torch::Tensor input, bool normalize)
{
  CHECK_INPUT(input);

  int B, D;
  if (input.dim() == 1) {
      B = 1;
      D = input.size(0);
  } else if (input.dim() == 2) {
      B = input.size(0);
      D = input.size(1);
  } else {
      TORCH_CHECK(false, "Input must be a 1D or 2D tensor");
  }
  
  // Check that D (the transform length) is a power of 2.
  int LL = 1;
  while (LL < D) {
      LL *= 2;
  }
  TORCH_CHECK(LL == D, "Hadamard transform length must be a power of 2");

  // Clone the input so we can work in-place per batch.
  torch::Tensor output = input.clone();
  
  fast_walsh_hadamard_transform_cuda_kernel(B, D, input, output, normalize);
  
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  m.def("fast_walsh_hadamard_transform", &fast_walsh_hadamard_transform, "Fast Walsh Hadamard Transform (CUDA)");
}
