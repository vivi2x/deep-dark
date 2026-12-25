#pragma once
// Network connections on Linux and Windows under the same names. No transfer waits: wait_for() says when one can go on.
#include <cstring>
#include <string>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace sockets {

#ifdef _WIN32
using Size = int;
inline void start() {
    static const int started = [] { WSADATA data; return WSAStartup(MAKEWORD(2, 2), &data); }();
    (void)started;
}
inline void close(int fd) { closesocket(SOCKET(fd)); }
inline std::string error_text() { return "Windows network error " + std::to_string(WSAGetLastError()); }
inline bool under_way() { return WSAGetLastError() == WSAEWOULDBLOCK; }
inline bool never_wait(int fd) { u_long on = 1; return ioctlsocket(SOCKET(fd), FIONBIO, &on) == 0; }
inline bool wait_for(int fd, short event, int milliseconds) {
    pollfd waiting{SOCKET(fd), event, 0};
    return WSAPoll(&waiting, 1, milliseconds) > 0;
}
constexpr int kOwnAddress = SO_EXCLUSIVEADDRUSE;          // SO_REUSEADDR would let a second program take the port
constexpr int kNoSignal = 0;
#else
using Size = socklen_t;
inline void start() {}
inline void close(int fd) { ::close(fd); }
inline std::string error_text() { return strerror(errno); }
inline bool under_way() { return errno == EINPROGRESS; }
inline bool never_wait(int fd) { return fcntl(fd, F_SETFL, O_NONBLOCK) == 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0; }
inline bool wait_for(int fd, short event, int milliseconds) {
    pollfd waiting{fd, event, 0};
    return poll(&waiting, 1, milliseconds) > 0;
}
constexpr int kOwnAddress = SO_REUSEADDR;                 // the port of a search that has just ended
constexpr int kNoSignal = MSG_NOSIGNAL;
#endif

// connect() with a limit. On failure error_text() has the reason.
inline bool connect_within(int fd, const addrinfo &a, int milliseconds) {
    if (connect(fd, a.ai_addr, Size(a.ai_addrlen)) == 0) return true;
    if (!under_way()) return false;
    int error = 0;
    Size size = sizeof error;
#ifdef _WIN32
    if (!wait_for(fd, POLLOUT, milliseconds)) error = WSAETIMEDOUT;
    else getsockopt(SOCKET(fd), SOL_SOCKET, SO_ERROR, reinterpret_cast<char *>(&error), &size);
    WSASetLastError(error);
#else
    if (!wait_for(fd, POLLOUT, milliseconds)) error = ETIMEDOUT;
    else getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &size);
    errno = error;
#endif
    return error == 0;
}

}  // namespace sockets
