/*
Checking whether DeviceTensor works as intended. 
upload and download should return the same numbers, double-free should not be an issue (if moving transfers ownership properly).
*/

#include <cstdio>
#include <utility>

#include "device_tensor.cuh"

int main() {
    Tensor original({2, 3});
    for (std::size_t i = 0; i < original.data.size(); ++i) {
        original.data[i] = 1.5f * i;
    }

    DeviceTensor on_gpu = upload(original);
    Tensor round_trip = download(on_gpu);

    bool values_match = (round_trip.shape == original.shape) && (round_trip.data == original.data);
    std::printf("round trip: %s\n", values_match ? "PASS" : "FAIL"); // PASS if true, FAIL otherwise
    round_trip.print();

    DeviceTensor moved_to = std::move(on_gpu);
    bool move_works = (on_gpu.device_data == nullptr) && (moved_to.device_data != nullptr); // ensuring ownership transferred (CPU should be nullptr, GPU should not)
    std::printf("move: %s\n", move_works ? "PASS" : "FAIL");
    return 0;  // destructors free the GPU memory here (not really easy way to check if destructor actually worked?)
}