#include "system.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

int usable_threads() {
    int threads = int(std::max(1u, std::thread::hardware_concurrency()));
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) threads = CPU_COUNT(&set);

    double quota = -1, period = 0;                        // CPU time per period in microseconds
    std::string text;
    if (std::ifstream v2("/sys/fs/cgroup/cpu.max"); v2 >> text >> period) {
        if (text != "max") quota = std::stod(text);
    } else {
        std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") >> quota;
        std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_period_us") >> period;
    }
    if (quota > 0 && period > 0) threads = std::min(threads, std::max(1, int(std::ceil(quota / period))));
    return threads;
}

// The number behind `name` in a file with a name and a number per line; 0 if it is not there.
static double field(const std::string &file, const std::string &name) {
    std::ifstream in(file);
    for (std::string line; std::getline(in, line);)
        if (line.starts_with(name + ' ')) return std::stod(line.substr(name.size()));
    return 0;
}
double free_memory() {
    double free = field("/proc/meminfo", "MemAvailable:") * 1024;
    // The limits of this process's cgroup and of those above it. File caches make room.
    const auto limit = [&](const std::string &folder, const char *limit_file, const char *usage_file, const std::string &total) {
        double most, used;
        if (std::ifstream(folder + limit_file) >> most && std::ifstream(folder + usage_file) >> used)
            free = std::min(free, std::max(1., most - used + field(folder + "/memory.stat", total + "inactive_file") +
                                                   field(folder + "/memory.stat", total + "active_file")));
    };
    std::string group;
    if (std::ifstream in("/proc/self/cgroup"); !std::getline(in, group) || !group.starts_with("0::/")) {
        limit("/sys/fs/cgroup/memory", "/memory.limit_in_bytes", "/memory.usage_in_bytes", "total_");    // version 1
        return free;
    }
    for (group = group.substr(3);; group.resize(group.rfind('/'))) {
        limit("/sys/fs/cgroup" + group, "/memory.max", "/memory.current", "");
        if (group.empty()) return free;
    }
}

// All threads block the signals and one waits for them, so that none interrupts a graphics driver: AMD's can hang if a Ctrl+C
// comes while it opens the card.
void on_stop(std::atomic<bool> &stopped) {
    sigset_t stops;
    sigemptyset(&stops);
    sigaddset(&stops, SIGINT);
    sigaddset(&stops, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &stops, nullptr);
    std::thread([&stopped, stops] {
        int number;
        do sigwait(&stops, &number); while (!stopped.exchange(true));
        signal(number, SIG_DFL);
        pthread_sigmask(SIG_UNBLOCK, &stops, nullptr);
        raise(number);
    }).detach();
}

void prefer_large_pages(void *memory, size_t bytes) { madvise(memory, bytes, MADV_HUGEPAGE); }

std::filesystem::path program_folder() {
    std::error_code error;
    return std::filesystem::read_symlink("/proc/self/exe", error).parent_path();
}

std::string output_of(const std::filesystem::path &program, const std::vector<std::string> &arguments) {
    std::vector<char *> argv{const_cast<char *>(program.c_str())};
    for (const std::string &argument : arguments) argv.push_back(const_cast<char *>(argument.c_str()));
    argv.push_back(nullptr);
    int ends[2];
    if (pipe2(ends, O_CLOEXEC) != 0) return "";
    const pid_t child = fork();
    if (child == 0) {
        setpgid(0, 0);
        prctl(PR_SET_PDEATHSIG, SIGKILL);                 // when the thread that started it ends
        dup2(ends[1], STDOUT_FILENO);
        sigset_t none;                                    // it would inherit what on_stop() blocks
        sigemptyset(&none);
        sigprocmask(SIG_SETMASK, &none, nullptr);
        execv(argv[0], argv.data());
        _exit(127);
    }
    close(ends[1]);
    std::string text;
    char part[256];
    for (ssize_t n; child > 0 && ((n = read(ends[0], part, sizeof part)) > 0 || (n < 0 && errno == EINTR));)
        if (n > 0) text.append(part, size_t(n));
    close(ends[0]);
    if (child > 0) while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
    return text;
}
