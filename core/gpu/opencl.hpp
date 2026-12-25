#pragma once
// What the OpenCL programs share: finding a card, building the kernels, buffers and launches.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace gpu::opencl {

inline void check(cl_int error, const char *what) {
    if (error) throw std::runtime_error("OpenCL error " + std::to_string(error) + ": " + what);
}

template <class T> T device_info(cl_device_id device, cl_device_info key) {
    T value{};
    clGetDeviceInfo(device, key, sizeof value, &value, nullptr);
    return value;
}
inline std::string device_name(cl_device_id device) {
    char name[256] = "";
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name - 1, name, nullptr);
    return name;
}

// All graphics cards of all platforms.
inline std::vector<cl_device_id> list_devices() {
    std::vector<cl_device_id> devices;
    cl_uint platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &platforms) || !platforms) return devices;
    std::vector<cl_platform_id> platform(platforms);
    clGetPlatformIDs(platforms, platform.data(), nullptr);
    for (cl_platform_id p : platform) {
        cl_uint n = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &n) || !n) continue;
        devices.resize(devices.size() + n);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n, &devices[devices.size() - n], nullptr);
    }
    return devices;
}

// Why the kernels cannot run on this card, or null.
inline const char *unsuitable(cl_device_id device) {
    if (device_info<cl_ulong>(device, CL_DEVICE_LOCAL_MEM_SIZE) < 32768) return "less than 32 KB of local memory";
    if (device_info<size_t>(device, CL_DEVICE_MAX_WORK_GROUP_SIZE) < 256) return "work-groups smaller than 256";
    return nullptr;
}

// The higher, the better. Vendors count compute units differently, so a card of its own goes before a processor's graphics.
inline std::tuple<bool, bool, cl_uint> rank(cl_device_id device) {
    return {!unsuitable(device), !device_info<cl_bool>(device, CL_DEVICE_HOST_UNIFIED_MEMORY),
            device_info<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS)};
}

// Card `number`, or the best one if it is negative; null if there is none or it is unsuitable, which is reported for `what`.
inline cl_device_id choose_device(int number, const char *what) {
    const std::vector<cl_device_id> devices = list_devices();
    cl_device_id best = nullptr;
    if (number >= 0) {
        if (size_t(number) < devices.size()) best = devices[size_t(number)];
    } else {
        for (cl_device_id d : devices)
            if (!best || rank(d) > rank(best)) best = d;
    }
    if (!best) return nullptr;
    if (const char *reason = unsuitable(best)) {
        fprintf(stderr, "%s cannot run the %s: %s\n", device_name(best).c_str(), what, reason);
        return nullptr;
    }
    return best;
}

// A card with a command queue and the kernels of one source.
class Program {
public:
    Program(cl_device_id device, const std::string &source) {
        cl_int error;
        // Both fail when other programs have filled the card's memory.
        context_ = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
        if (error) throw std::runtime_error("cannot open the card (OpenCL error " + std::to_string(error) + ")");
        queue_ = clCreateCommandQueue(context_, device, 0, &error);
        if (error) {
            clReleaseContext(context_);
            throw std::runtime_error("cannot open the card's queue (OpenCL error " + std::to_string(error) + ")");
        }
        const char *text = source.c_str();
        program_ = clCreateProgramWithSource(context_, 1, &text, nullptr, &error);
        check(error, "program");
        if (clBuildProgram(program_, 1, &device, "", nullptr, nullptr)) {
            std::string log(1 << 16, '\0');
            clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG, log.size() - 1, log.data(), nullptr);
            fprintf(stderr, "%s\n", log.c_str());
            throw std::runtime_error("the driver cannot build the kernels");
        }
    }
    ~Program() {
        for (cl_mem m : buffers_) clReleaseMemObject(m);
        for (cl_kernel k : kernels_) clReleaseKernel(k);
        clReleaseProgram(program_);
        clReleaseCommandQueue(queue_);
        clReleaseContext(context_);
    }
    Program(const Program &) = delete;
    Program &operator=(const Program &) = delete;

    // Both live as long as the program.
    cl_kernel kernel(const char *name) {
        cl_int error;
        kernels_.push_back(clCreateKernel(program_, name, &error));
        check(error, name);
        return kernels_.back();
    }
    cl_mem buffer(size_t bytes) {
        cl_int error;
        buffers_.push_back(clCreateBuffer(context_, CL_MEM_READ_WRITE, bytes, nullptr, &error));
        // Many drivers look for the memory only at the first use.
        const cl_uchar zero = 0;
        if (!error) error = clEnqueueFillBuffer(queue_, buffers_.back(), &zero, 1, 0, bytes, 0, nullptr, nullptr);
        if (!error) error = clFinish(queue_);
        if (error) throw std::runtime_error("no memory for the buffers (OpenCL error " + std::to_string(error) + ")");
        return buffers_.back();
    }
    template <class T> cl_mem buffer(const std::vector<T> &from) {
        const cl_mem m = buffer(from.size() * sizeof(T));
        write(m, 0, from.data(), from.size() * sizeof(T), true);
        return m;
    }

    void clear(cl_mem m, size_t bytes) {
        const cl_uint zero = 0;
        check(clEnqueueFillBuffer(queue_, m, &zero, 4, 0, bytes, 0, nullptr, nullptr), "clear");
    }
    void write(cl_mem m, size_t offset, const void *from, size_t bytes, bool wait) {
        check(clEnqueueWriteBuffer(queue_, m, wait, offset, bytes, from, 0, nullptr, nullptr), "write");
    }
    void read(cl_mem m, void *to, size_t bytes) {
        check(clEnqueueReadBuffer(queue_, m, CL_TRUE, 0, bytes, to, 0, nullptr, nullptr), "read");
    }
    void flush() { check(clFlush(queue_), "flush"); }
    void finish() noexcept { clFinish(queue_); }
    template <class... Arguments> void launch(cl_kernel kernel, size_t items, size_t group, const Arguments &...arguments) {
        cl_uint i = 0;
        (check(clSetKernelArg(kernel, i++, sizeof arguments, &arguments), "argument"), ...);
        items = (items + group - 1) / group * group;
        check(clEnqueueNDRangeKernel(queue_, kernel, 1, nullptr, &items, &group, 0, nullptr, nullptr), "launch");
    }

private:
    cl_context context_;
    cl_command_queue queue_;
    cl_program program_;
    std::vector<cl_kernel> kernels_;
    std::vector<cl_mem> buffers_;
};

}  // namespace gpu::opencl
