#pragma once
// What the operating system knows and does: usable processor threads, free memory, other programs.
#include <atomic>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

// Processor threads this process may use: affinity mask and container quota included.
int usable_threads();

// Bytes of memory that this process can take without swapping, within the limits of its container; 0 if unknown.
double free_memory();

// Sets `stopped` on Ctrl+C and when the system asks this program to end. With `stopped` set already, either of the two
// ends the program at once.
// To be called before other threads start.
void on_stop(std::atomic<bool> &stopped);

// Asks for pages of 2 MB behind a piece of memory. Windows gives them only to users with a right that nobody has at first.
void prefer_large_pages(void *memory, size_t bytes);

// The folder that this program lies in.
std::filesystem::path program_folder();

// Runs a program and returns what it prints, nothing if it cannot start. It ends with this one, but not by a Ctrl+C that is
// meant for this one. The arguments have no spaces.
std::string output_of(const std::filesystem::path &program, const std::vector<std::string> &arguments);
