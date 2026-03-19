.PHONY: cuda thrust bench_cuda bench_thrust

cuda:
	nvcc ./cuda_impl/cuda.cu -o ./cuda_impl/cuda

thrust:
	nvcc --compiler-bindir=`which g++` ./thrust_impl/thrust.cu -o ./thrust_impl/thrust

test:
	./cuda_impl/cuda test/gaussian_v10_s12.txt 12

bench_cuda:
	for size in 16 18 20 22 24 26 28 ; do \
		./cuda_impl/cuda test/gaussian_v10_s$$size.txt $$size; \
		./cuda_impl/cuda test/gaussian_v50_s$$size.txt $$size; \
		./cuda_impl/cuda test/random_s$$size.txt $$size; \
	done

bench_thrust:
	for size in 16 18 20 22 24 26 28 ; do \
		./thrust_impl/thrust test/gaussian_v10_s$$size.txt $$size; \
		./thrust_impl/thrust test/gaussian_v50_s$$size.txt $$size; \
		./thrust_impl/thrust test/random_s$$size.txt $$size; \
	done

