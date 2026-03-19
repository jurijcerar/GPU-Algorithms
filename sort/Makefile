.PHONY: cuda thrust bench_cuda bench_thrust_1 bench_thrust_2 bench_thrust_3 test

cuda:
	nvcc --compiler-bindir=`which g++` ./cuda_impl/cuda.cu -o ./cuda_impl/cuda

thrust:
	nvcc --compiler-bindir=`which g++` -D POLICY_1 ./thrust_impl/thrust.cu -o ./thrust_impl/thrust_1
	nvcc --compiler-bindir=`which g++` -D POLICY_2 ./thrust_impl/thrust.cu -o ./thrust_impl/thrust_2
	nvcc --compiler-bindir=`which g++` -D POLICY_3 ./thrust_impl/thrust.cu -o ./thrust_impl/thrust_3

test:
	./thrust_impl/thrust_2 test/random_s28.txt 28
	./thrust_impl/thrust_2 test/sorted_asc_s28.txt 28
	./thrust_impl/thrust_2 test/sorted_desc_s28.txt 28
	./thrust_impl/thrust_2 test/few_unique_s28.txt 28

bench_cuda:
	for size in 16 18 20 22 24 26 28 ; do \
		./cuda_impl/cuda test/random_s$$size.txt $$size; \
		./cuda_impl/cuda test/sorted_asc_s$$size.txt $$size; \
		./cuda_impl/cuda test/sorted_desc_s$$size.txt $$size; \
		./cuda_impl/cuda test/few_unique_s$$size.txt $$size; \
	done

bench_thrust_1:
	for size in 16 18 20 22 24 26 28 ; do \
		./thrust_impl/thrust_1 test/random_s$$size.txt $$size; \
		./thrust_impl/thrust_1 test/sorted_asc_s$$size.txt $$size; \
		./thrust_impl/thrust_1 test/sorted_desc_s$$size.txt $$size; \
		./thrust_impl/thrust_1 test/few_unique_s$$size.txt $$size; \
	done

bench_thrust_2:
	for size in 16 18 20 22 24 26 28 ; do \
		./thrust_impl/thrust_2 test/random_s$$size.txt $$size; \
		./thrust_impl/thrust_2 test/sorted_asc_s$$size.txt $$size; \
		./thrust_impl/thrust_2 test/sorted_desc_s$$size.txt $$size; \
		./thrust_impl/thrust_2 test/few_unique_s$$size.txt $$size; \
	done

bench_thrust_3:
	for size in 16 18 20 22 24 26 28 ; do \
		./thrust_impl/thrust_3 test/random_s$$size.txt $$size; \
		./thrust_impl/thrust_3 test/sorted_asc_s$$size.txt $$size; \
		./thrust_impl/thrust_3 test/sorted_desc_s$$size.txt $$size; \
		./thrust_impl/thrust_3 test/few_unique_s$$size.txt $$size; \
	done
