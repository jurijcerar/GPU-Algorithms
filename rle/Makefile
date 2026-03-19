.PHONY: cuda thrust bench_cuda bench_thrust test

cuda:
	nvcc --compiler-bindir=`which g++` ./cuda_impl/cuda.cu -o ./cuda_impl/cuda

thrust:
	nvcc --compiler-bindir=`which g++` ./thrust_impl/thrust.cu -o ./thrust_impl/thrust

test:
	./cuda_impl/cuda test/all_same_s20.txt 20;
	./cuda_impl/cuda test/no_repeats_s20.txt 20;

bench_cuda:
	for size in 16 18 20 22 24 26 28 ; do \
		./cuda_impl/cuda test/all_same_s$$size.txt $$size; \
		./cuda_impl/cuda test/no_repeats_s$$size.txt $$size; \
		./cuda_impl/cuda test/mixed_runs_s$$size.txt $$size; \
		./cuda_impl/cuda test/varied_long_runs_s$$size.txt $$size; \
	done

bench_thrust:
	for size in 16 18 20 22 24 26 28 ; do \
		./thrust_impl/thrust test/all_same_s$$size.txt $$size; \
		./thrust_impl/thrust test/no_repeats_s$$size.txt $$size; \
		./thrust_impl/thrust test/mixed_runs_s$$size.txt $$size; \
		./thrust_impl/thrust test/varied_long_runs_s$$size.txt $$size; \
	done

