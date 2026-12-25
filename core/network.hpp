#pragma once
// Optional: several computers share gated seeds. One serves the best seeds of its pool while more than a reserve are waiting,
// others fetch them. A fetching computer asks only for seeds above its own cut, so no split has to be configured.
//
// Protocol: one request per connection. "GET <n> <min_amplitude>\n" is answered by "<count>\n" and one
// "<seed> <amplitude>\n" line per seed. There is no authentication: use it in a trusted network only.
#include "seed_pool.hpp"
#include <atomic>
#include <string>

// Serves on "ADDRESS:PORT" until `stop` is set, while more than `keep` seeds are waiting in the pool.
// listen_on() is separate so that a wrong address is reported before the search starts; it exits with a message.
int listen_on(const std::string &address);
void serve_seeds(int socket, SeedPool &pool, size_t keep, const std::atomic<bool> &stop);

// Fetches from "HOST:PORT" until `stop` is set; keeps trying while the other computer cannot be reached.
void pull_seeds(const std::string &address, SeedPool &pool, const std::atomic<bool> &stop);
