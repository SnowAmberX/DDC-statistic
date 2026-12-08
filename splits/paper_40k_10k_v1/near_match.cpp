// Enumerate all abstract pairs satisfying a parameterized n-gram containment rule:
//   shared_distinct_ngrams >= max(min_shared, ceil(shorter_size * num / den))
// Usage: near_v2 <abstracts.txt> <edges.txt> <n> <min_shared> <num> <den>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
using namespace std;

using Id = uint32_t;
using Hash = uint64_t;

Hash token_hash(const string& token) {
    Hash h = 14695981039346656037ULL;
    for (unsigned char c : token) h = (h ^ c) * 1099511628211ULL;
    return h;
}

vector<Hash> n_grams(const string& line, size_t n) {
    istringstream words(line);
    string word;
    vector<Hash> tokens, grams;
    while (words >> word) tokens.push_back(token_hash(word));
    if (tokens.size() < n) return grams;
    grams.reserve(tokens.size() - n + 1);
    for (size_t i = n - 1; i < tokens.size(); ++i) {
        Hash hash = 0;
        for (size_t k = i + 1 - n; k <= i; ++k) {
            hash = hash * 0x9e3779b185ebca87ULL + tokens[k];
        }
        grams.push_back(hash);
    }
    sort(grams.begin(), grams.end());
    grams.erase(unique(grams.begin(), grams.end()), grams.end());
    return grams;
}

int main(int argc, char** argv) {
    if (argc != 7) {
        cerr << "Usage: near_v2 <abstracts> <edges> <n> <min_shared> <num> <den>\n";
        return 2;
    }
    const size_t n = static_cast<size_t>(stoull(argv[3]));
    const size_t min_shared = static_cast<size_t>(stoull(argv[4]));
    const size_t num = static_cast<size_t>(stoull(argv[5]));
    const size_t den = static_cast<size_t>(stoull(argv[6]));
    if (n == 0 || den == 0 || num > den) return 2;

    auto required_overlap = [&](size_t shorter_size) -> size_t {
        size_t prop = num == 0 ? 0 : (num * shorter_size + den - 1) / den;
        return max(min_shared, prop);
    };

    ifstream in(argv[1]);
    ofstream out(argv[2]);
    if (!in || !out) return 2;

    vector<pair<Hash, Id>> entries;
    vector<vector<Id>> docs;
    string line;
    while (getline(in, line)) {
        if (docs.size() >= numeric_limits<Id>::max() - 1) {
            cerr << "Document count exceeds uint32 capacity\n";
            return 3;
        }
        Id id = static_cast<Id>(docs.size());
        docs.emplace_back();
        auto grams = n_grams(line, n);
        if (grams.size() >= min_shared) {
            for (Hash h : grams) entries.emplace_back(h, id);
        }
    }
    if (entries.size() >= numeric_limits<Id>::max() - 1) {
        cerr << "Posting count exceeds uint32 capacity\n";
        return 3;
    }
    sort(entries.begin(), entries.end());
    vector<Id> starts, postings;
    postings.reserve(entries.size());
    for (size_t j = 0; j < entries.size(); ++j) {
        if (j == 0 || entries[j].first != entries[j - 1].first) {
            starts.push_back(static_cast<Id>(j));
        }
        docs[entries[j].second].push_back(static_cast<Id>(starts.size() - 1));
        postings.push_back(entries[j].second);
    }
    starts.push_back(static_cast<Id>(entries.size()));
    vector<pair<Hash, Id>>().swap(entries);

    vector<Id> seen(docs.size(), UINT32_MAX);
    size_t matched = 0;
    for (Id i = 0; i < docs.size(); ++i) {
        const auto& a = docs[i];
        if (a.empty()) continue;
        const size_t required = required_overlap(a.size());
        if (required == 0 || required > a.size()) continue;
        auto keys = a;
        const size_t prefix = a.size() - required + 1;
        auto rare_first = [&](Id u, Id v) {
            return make_pair(starts[u + 1] - starts[u], u) <
                   make_pair(starts[v + 1] - starts[v], v);
        };
        partial_sort(keys.begin(), keys.begin() + prefix, keys.end(), rare_first);
        for (size_t k = 0; k < prefix; ++k) {
            Id key = keys[k];
            for (Id p = starts[key]; p < starts[key + 1]; ++p) {
                Id j = postings[p];
                const auto& b = docs[j];
                if (b.size() < a.size() || (a.size() == b.size() && j <= i) || seen[j] == i) {
                    continue;
                }
                seen[j] = i;
                size_t x = 0, y = 0, hits = 0;
                while (x < a.size() && y < b.size() &&
                       hits + min(a.size() - x, b.size() - y) >= required) {
                    if (a[x] < b[y]) {
                        ++x;
                    } else if (a[x] > b[y]) {
                        ++y;
                    } else {
                        ++hits;
                        ++x;
                        ++y;
                    }
                    if (hits >= required) {
                        out << i << ' ' << j << '\n';
                        ++matched;
                        break;
                    }
                }
            }
        }
    }
    out.flush();
    cerr << "n=" << n << " docs=" << docs.size() << " pairs=" << matched << '\n';
    return (in.eof() && out.good()) ? 0 : 2;
}
