// Exact search of completed 64-cell visual fields in pretraining windows.
// Index all candidate fields at every admitted position. The rolling key
// only narrows the search. A positive mark requires equality of 48 bytes.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Word = uint16_t;
using Hash = uint64_t;
constexpr unsigned Width = 64, Length = 24, Limit = 8192;
constexpr Hash Base = 1000003;
constexpr unsigned Buckets = 1u << 25;

template <class Accept>
void scan(const Word *x, Accept accept) {
  Hash key = 0, factor = 1;
  unsigned live = 0;
  for (unsigned j = 0; j < Width; ++j) {
    if (x[j] > Limit) throw std::invalid_argument("address overflow");
    live = x[j] && x[j] < Limit ? live + 1 : 0;
    key = key * Base + x[j];
    if (j < Length) factor *= Base;
    else key -= factor * x[j - Length];
    if (live >= Length) {
      const auto bucket = (key ^ (key >> 27)) % Buckets;
      accept(bucket, j + 1 - Length);
    }
  }
}
struct Link {
  uint32_t next, where;
};
}
int main(int argc, char **argv) {
  // Query rows from stdin, then matching bits for each corpus, in argv order.
  if (argc < 3) return 2;
  const auto n = std::stoul(argv[1]);
  if (!n || n > 1000000) return 3;
  std::vector<Word> data(n * Width);
  const auto bytes = data.size() * sizeof(Word);
  if (!std::cin.read(reinterpret_cast<char*>(data.data()), bytes)
      || std::cin.peek() != std::char_traits<char>::eof()) return 4;
  std::vector<uint32_t> head(Buckets, 0);
  std::vector<Link> links(1);
  links.reserve(1 + (Width - Length + 1) * n);
  for (unsigned i = 0; i < n; ++i)
    scan(&data[i*Width], [&](unsigned h, unsigned offset) {
      links.push_back({head[h], i*Width + offset});
      head[h] = links.size() - 1;
    });
  std::cerr << "searchable " << links.size() - 1 << '\n';
  for (int file = 2; file < argc; ++file) {
    std::vector<unsigned char> hit(n, 0);
    std::ifstream in(argv[file], std::ios::binary);
    if (!in) return 5;
    std::array<Word,Width> row;
    size_t lines = 0;
    while (in.read(reinterpret_cast<char*>(row.data()), sizeof(row))) {
      ++lines;
      scan(row.data(), [&](unsigned h, unsigned offset) {
        for (auto cur = head[h]; cur; cur = links[cur].next) {
          const auto index = links[cur].where;
          if (!hit[index / Width] &&
              !std::memcmp(&data[index], &row[offset], Length*sizeof(Word)))
            hit[index / Width] = 1;
        }
      });
    }
    if (!in.eof() || in.gcount() || !lines) return 6;
    std::cerr << "scanned " << lines << '\n';
    std::cout.write(reinterpret_cast<const char*>(hit.data()), hit.size());
  }
  return !std::cout;
}
