#include "network.hpp"
#include "sockets.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <thread>

namespace {

constexpr size_t kMaxSeeds = 1024;                        // per request
constexpr int kTimeoutSeconds = 5;

// A connection. All its transfers together may take kTimeoutSeconds, and `stop` ends them.
class Socket {
public:
    Socket(int fd, const std::atomic<bool> &stop) : fd_(fd), stop_(stop) {}
    ~Socket() { if (fd_ >= 0) sockets::close(fd_); }
    Socket(const Socket &) = delete;
    Socket &operator=(const Socket &) = delete;

    bool send_all(const std::string &text) const {
        for (size_t sent = 0; sent < text.size();) {
            if (!wait_for(POLLOUT)) return false;
            const auto n = send(fd_, text.data() + sent, text.size() - sent, sockets::kNoSignal);
            if (n <= 0) return false;
            sent += size_t(n);
        }
        return true;
    }
    // Reads up to the first line end (one_line) or to the end of the connection.
    std::string receive(size_t limit, bool one_line) const {
        std::string text;
        char part[4096];
        while (text.size() < limit && !(one_line && text.find('\n') != std::string::npos) && wait_for(POLLIN)) {
            const auto n = recv(fd_, part, sizeof part, 0);
            if (n <= 0) break;
            text.append(part, size_t(n));
        }
        return text;
    }

private:
    using Clock = std::chrono::steady_clock;
    const int fd_;
    const std::atomic<bool> &stop_;
    const Clock::time_point end_ = Clock::now() + std::chrono::seconds(kTimeoutSeconds);

    bool wait_for(short event) const {
        while (!stop_ && Clock::now() < end_)
            if (sockets::wait_for(fd_, event, 100)) return true;
        return false;
    }
};

// Opens a socket for "HOST:PORT" with `use` = bind + listen or connect. Returns -1 and sets the reason on failure.
template <class Use>
int open_socket(const std::string &address, Use &&use, std::string &reason) {
    const size_t colon = address.rfind(':');              // read_options() has checked the form
    std::string host = address.substr(0, colon);
    if (host.size() > 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
    sockets::start();
    addrinfo hints{}, *list = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    if (const int error = getaddrinfo(host.c_str(), address.c_str() + colon + 1, &hints, &list)) {
        reason = gai_strerror(error);
        return -1;
    }
    int fd = -1;
    for (const addrinfo *a = list; a && fd < 0; a = a->ai_next) {
        fd = int(socket(a->ai_family, a->ai_socktype, a->ai_protocol));
        if (fd >= 0 && sockets::never_wait(fd) && use(fd, *a)) break;
        reason = sockets::error_text();
        if (fd >= 0) sockets::close(fd);
        fd = -1;
    }
    freeaddrinfo(list);
    return fd;
}

void sleep_unless(const std::atomic<bool> &stop, int milliseconds) {
    for (int t = 0; t < milliseconds && !stop; t += 100) std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

}  // namespace

int listen_on(const std::string &address) {
    std::string reason;
    const int fd = open_socket(address, [](int s, const addrinfo &a) {
        const int on = 1;
        setsockopt(s, SOL_SOCKET, sockets::kOwnAddress, reinterpret_cast<const char *>(&on), sizeof on);
        return bind(s, a.ai_addr, sockets::Size(a.ai_addrlen)) == 0 && listen(s, 16) == 0;
    }, reason);
    if (fd < 0) {
        fprintf(stderr, "serve=%s: %s\n", address.c_str(), reason.c_str());
        exit(2);
    }
    return fd;
}

void serve_seeds(int socket, SeedPool &pool, size_t keep, const std::atomic<bool> &stop) {
    const Socket listener(socket, stop);
    while (!stop) {
        if (!sockets::wait_for(socket, POLLIN, 200)) continue;
        const int fd = int(accept(socket, nullptr, nullptr));
        if (fd < 0) continue;
        const Socket client(fd, stop);
        if (!sockets::never_wait(fd)) continue;
        size_t n = 0;
        float min_amplitude = 0;
        if (sscanf(client.receive(128, true).c_str(), "GET %zu %f", &n, &min_amplitude) != 2) continue;
        const std::vector<gate::Seed> seeds = pool.take_surplus(std::min(n, kMaxSeeds), min_amplitude, keep);
        std::string reply = std::to_string(seeds.size()) + "\n";
        char line[64];
        for (const gate::Seed &s : seeds) {
            snprintf(line, sizeof line, "%lld %.6f\n", (long long)s.seed, s.amplitude);
            reply += line;
        }
        client.send_all(reply);
    }
}

void pull_seeds(const std::string &address, SeedPool &pool, const std::atomic<bool> &stop) {
    bool reported = false;
    while (!stop) {
        const float cut = pool.next_cut();
        std::string reason, reply;
        const int fd = open_socket(address, [](int s, const addrinfo &a) {
            return sockets::connect_within(s, a, kTimeoutSeconds * 1000);
        }, reason);
        if (fd < 0) {
            if (!reported) fprintf(stderr, "pull=%s: %s, trying again every 5 s\n", address.c_str(), reason.c_str());
            reported = true;
            sleep_unless(stop, 5000);
            continue;
        }
        {
            const Socket server(fd, stop);
            char request[64];
            snprintf(request, sizeof request, "GET %zu %.6f\n", kMaxSeeds, cut);
            if (server.send_all(request)) reply = server.receive(64 * (kMaxSeeds + 1), false);
        }
        std::istringstream in(reply);
        size_t count = 0;
        std::vector<gate::Seed> seeds;
        in >> count;
        long long seed;
        float amplitude;
        while (seeds.size() < std::min(count, kMaxSeeds) && in >> seed >> amplitude)
            if (amplitude >= cut - 1e-5f && std::isfinite(amplitude)) seeds.push_back({uint64_t(seed), amplitude});
        if (reported) fprintf(stderr, "pull=%s: connected\n", address.c_str());
        reported = false;
        const bool more = seeds.size() == kMaxSeeds;
        pool.push(seeds);
        if (!more) sleep_unless(stop, 500);
    }
}
