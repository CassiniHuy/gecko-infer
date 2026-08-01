import torch
import math, time
from fast_walsh_hadamard_transform import fast_walsh_hadamard_transform as fast_walsh_hadamard_transform_cuda


runs_per_size = 100

# hadamard sizes
# test_sizes_m = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
# test_sizes_m = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
test_sizes_m = [32768]

# test_elem_counts = [1 << i for i in range(9, 26, 1)] # 32MB # 64MB # 2**28 = 256M
test_elem_counts = [size * 256 for size in test_sizes_m] # 32MB # 64MB # 2**28 = 256M

print("test_sizes_m: ", test_sizes_m)
print("test_elem_counts: ", test_elem_counts)

test_count = len(test_sizes_m) * len(test_elem_counts)
tests_done = 0
failed_tests = 0

def get_scale(size):
    return math.sqrt(1 / size)

def test_hadamard_transform_inplace_rowmajor(a: torch.Tensor):
    fast_walsh_hadamard_transform_cuda(a, False)
    return a

torch.manual_seed(0)


for m in test_sizes_m:
    for elem_c in test_elem_counts:
        if elem_c < m:
            tests_done += runs_per_size
            if tests_done % 100 == 0 or tests_done == test_count:
                print(f'{tests_done}/{test_count} tests done')
            continue
        print(f'Testing size {m}x{elem_c // m}')

        a = torch.randn((elem_c // m, m), device='cuda', dtype=torch.float32)
        # run in a row so that warmup is valid
        a_result = a # we can clobber the result cause we are only interested in timing
        start_time = time.time()
        for i in range(runs_per_size):
            a_result = test_hadamard_transform_inplace_rowmajor(a_result)
        elapsed_time = time.time() - start_time
        print(f'Elapsed time: {elapsed_time:.3f} s for {runs_per_size} runs')
        # a_truth = a
        # for i in range(runs_per_size):
        #     a_truth = truth_hadamard_transform_inplace(a_truth)
        a_memcpy = a
        # also can compare timing to memcpy
        temp = torch.empty_like(a)
        for i in range(runs_per_size):
            temp.copy_(a_memcpy)
        # do nothing with results since we are only interested in timing
        # NOTE: make sure to disable clearing cache in Nsight Compute

        tests_done += 1
        if tests_done % 100 == 0 or tests_done == test_count:
            print(f'{tests_done}/{test_count} size tests done')
