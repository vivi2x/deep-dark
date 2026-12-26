// system.hpp for Windows; system.cpp is the one for Linux.
#include "system.hpp"
#include <algorithm>
#include <bit>
#include <csignal>
#include <thread>
#include <windows.h>

int usable_threads() {
    DWORD_PTR mine = 0, all = 0;                          // both 0 for a process on more than 64 processor threads
    if (GetProcessAffinityMask(GetCurrentProcess(), &mine, &all) && mine) return std::popcount(uint64_t(mine));
    return int(std::max(1u, std::thread::hardware_concurrency()));
}

double free_memory() {
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof memory;
    return GlobalMemoryStatusEx(&memory) ? double(memory.ullAvailPhys) : 0;
}

static std::atomic<bool> *stop_flag;
static void stop(int number) {
    if (stop_flag->exchange(true)) ExitProcess(STATUS_CONTROL_C_EXIT);    // as Windows does it; raise() would exit with 3
    signal(number, stop);                                 // Windows forgets the handler at every call
}
void on_stop(std::atomic<bool> &stopped) {
    stop_flag = &stopped;
    SetConsoleCtrlHandler(nullptr, FALSE);                // some terminals start their programs deaf to Ctrl+C
    for (const int number : {SIGINT, SIGBREAK, SIGTERM}) signal(number, stop);    // and some send Ctrl+Break in its place
}

void prefer_large_pages(void *, size_t) {}

std::filesystem::path program_folder() {
    std::wstring path(1 << 15, L'\0');                    // the longest that Windows knows
    path.resize(GetModuleFileNameW(nullptr, path.data(), DWORD(path.size())));
    return std::filesystem::path(path).parent_path();
}

std::string output_of(const std::filesystem::path &program, const std::vector<std::string> &arguments) {
    std::wstring command = L'"' + program.wstring() + L".exe\"";
    for (const std::string &argument : arguments) command += L' ' + std::wstring(argument.begin(), argument.end());

    SECURITY_ATTRIBUTES inherited{sizeof inherited, nullptr, TRUE};
    HANDLE from, to;
    if (!CreatePipe(&from, &to, &inherited, 0)) return "";
    SetHandleInformation(from, HANDLE_FLAG_INHERIT, 0);
    // Windows ends what is in the job when the last handle to it closes, that is with this program.
    const HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits);

    STARTUPINFOW start{};
    start.cb = sizeof start;
    start.dwFlags = STARTF_USESTDHANDLES;
    start.hStdOutput = to;
    start.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION child{};
    const bool runs = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED,
                                     nullptr, nullptr, &start, &child);
    CloseHandle(to);
    std::string text;
    if (runs) {
        AssignProcessToJobObject(job, child.hProcess);
        ResumeThread(child.hThread);
        char part[256];
        for (DWORD n; ReadFile(from, part, sizeof part, &n, nullptr) && n;) text.append(part, n);
        WaitForSingleObject(child.hProcess, INFINITE);
        CloseHandle(child.hThread);
        CloseHandle(child.hProcess);
    }
    CloseHandle(from);
    CloseHandle(job);
    return text;
}
