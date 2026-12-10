// Exact longest common substring from many short queries against a streamed corpus.
// Construct the suffix automaton on the queries to keep memory independent of corpus size.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

struct State {
    int length = 0;
    int link = -1;
    std::unordered_map<int, int> edge;
    int best = 0;
    int64_t witness = -1;
};

class Matches {
    std::vector<State> state{State{}};
    int last = 0;
    int cursor = 0;
    int matched = 0;

    void record(int id, int length, int64_t end) {
        if (length > state[id].best) {
            state[id].best = length;
            state[id].witness = end;
        }
    }

public:
    int append(int symbol) {
        const int next = state.size();
        state.emplace_back();
        state[next].length = state[last].length + 1;
        int from = last;
        while (from >= 0 && !state[from].edge.count(symbol)) {
            state[from].edge[symbol] = next;
            from = state[from].link;
        }
        if (from < 0) {
            state[next].link = 0;
        } else {
            int to = state[from].edge.at(symbol);
            if (state[from].length + 1 == state[to].length) {
                state[next].link = to;
            } else {
                int clone = state.size();
                State copy = state[to];
                copy.length = state[from].length + 1;
                state.push_back(std::move(copy));
                while (from >= 0) {
                    auto it = state[from].edge.find(symbol);
                    if (it == state[from].edge.end() || it->second != to) break;
                    it->second = clone;
                    from = state[from].link;
                }
                state[to].link = state[next].link = clone;
            }
        }
        last = next;
        return next;
    }

    void read(int token, int64_t end) {
        if (token == 256) { cursor = 0; matched = 0; return; }
        while (true) {
            auto it = state[cursor].edge.find(token);
            if (it != state[cursor].edge.end()) {
                cursor = it->second;
                record(cursor, ++matched, end);
                return;
            }
            if (!cursor) { matched = 0; return; }
            cursor = state[cursor].link;
            matched = state[cursor].length;
        }
    }

    void finish() {
        std::vector<int> order(state.size());
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){ return state[a].length < state[b].length; });
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const State &child = state[*it];
            if (child.link >= 0)
                record(child.link, std::min(child.best, state[child.link].length), child.witness);
        }
        for (int id : order) {
            int parent = state[id].link;
            if (parent >= 0) record(id, state[parent].best, state[parent].witness);
        }
    }

    const State &get(int id) const { return state[id]; }
};

int main(int argc, char **argv) {
    if (argc!=3) return 2;
    std::ifstream queries(argv[1]), corpus(argv[2],std::ios::binary);
    if (!queries || !corpus) throw std::runtime_error("input open failed");
    Matches automaton;
    std::vector<std::vector<int>> endpoints;
    size_t length;
    while (queries >> length) {
        endpoints.emplace_back();
        for (size_t i=0; i<length; ++i) {
            int symbol;
            if (!(queries >> symbol) || symbol == 256 || symbol < 0 || symbol >= 8192)
                throw std::runtime_error("bad query token");
            endpoints.back().push_back(automaton.append(symbol));
        }
        automaton.append(8192);
    }
    if (!queries.eof()) throw std::runtime_error("bad query length");
    int64_t offset=0;
    std::vector<unsigned char> buffer(1<<20);
    while (corpus.read(reinterpret_cast<char *>(buffer.data()),buffer.size()) || corpus.gcount()) {
        if (corpus.gcount()%2) throw std::runtime_error("odd byte count");
        for (std::streamsize p=0;p<corpus.gcount();p+=2)
            automaton.read(buffer[p] | (buffer[p+1]<<8),offset++);
    }
    if (!corpus.eof()) throw std::runtime_error("input read failed");
    automaton.finish();
    for (const auto &row : endpoints) {
        int best=0, end=-1;
        int64_t witness=-1;
        std::vector<int> cover16(row.size()+1),cover32(row.size()+1);
        for (int j=0;j<static_cast<int>(row.size());++j) {
            const State &s=automaton.get(row[j]);
            int length=std::min(s.best,j+1);
            if (length>best) { best=length;end=j;witness=s.witness; }
            for (int size : {16,32}) if(length>=size) {
                auto &diff=size==16 ? cover16 : cover32;
                ++diff[j-length+1]; --diff[j+1];
            }
        }
        auto coverage=[&](std::vector<int> &x) {
            std::partial_sum(x.begin(),x.end(),x.begin());
            return std::count_if(x.begin(),x.end(),[](int v){return v>0;});
        };
        std::cout << best << ' ' << end << ' ' << witness << ' ' << coverage(cover16) << ' ' << coverage(cover32) << '\n';
    }
}
