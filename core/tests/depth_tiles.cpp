// Place style below the ground: the fills on tiles (shape_tiles.hpp).
//   test_tiles [WORLDS=8] [STARTS=24]
#include "shape_tiles.hpp"
#include <cstdlib>

int main(int argc, char **argv) { return !compare_shape(argc > 1 ? atoi(argv[1]) : 8, argc > 2 ? atoi(argv[2]) : 24); }
