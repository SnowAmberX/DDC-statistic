// Enumerate all abstract pairs satisfying the documented five-word containment rule.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>
using namespace std;
using Id=uint32_t;
using Hash=uint64_t;
Hash token_hash(const string& token) {
    Hash h=14695981039346656037ULL;
    for(unsigned char c:token) h=(h^c)*1099511628211ULL;
    return h;
}
vector<Hash> five_grams(const string& line) {
    istringstream words(line);
    string word;
    vector<Hash> tokens, grams;
    while(words >> word) tokens.push_back(token_hash(word));
    for(size_t i = 4; i < tokens.size(); ++i) {
        Hash hash = 0;
        for(size_t k = i - 4; k <= i; ++k) hash = hash * 0x9e3779b185ebca87ULL + tokens[k];
        grams.push_back(hash);
    }
    sort(grams.begin(), grams.end());
    grams.erase(unique(grams.begin(), grams.end()), grams.end());
    return grams;
}

size_t required_overlap(size_t shorter_size) {
    return max<size_t>(20, (4 * shorter_size + 4) / 5);
}

// Only the marked reference corpus is indexed. Candidates are processed one at
// a time and never compared with one another or added to the reference index.
int compare_references(const char* reference, const char* candidates, const char* pairs) {
    ifstream known(reference), candidates_in(candidates);
    ofstream out(pairs);
    if (!known || !candidates_in || !out) return 2;
    unordered_map<Hash, vector<Id>> postings;
    vector<size_t> sizes;
    string line;
    while (getline(known, line)) {
        auto grams = five_grams(line);
        Id ref = sizes.size();
        sizes.push_back(grams.size());
        if (grams.size() >= 20)
            for (Hash h : grams) postings[h].push_back(ref);
    }
    vector<size_t> hits(sizes.size());
    for (Id candidate = 0; getline(candidates_in, line); ++candidate) {
        auto grams = five_grams(line);
        if (grams.size() < 20) continue;
        vector<Id> touched;
        for (Hash h : grams) {
            auto pos = postings.find(h);
            if (pos == postings.end()) continue;
            for (Id ref : pos->second)
                if (hits[ref]++ == 0) touched.push_back(ref);
        }
        sort(touched.begin(), touched.end());
        for (Id ref : touched) {
            size_t shorter = min(sizes[ref], grams.size());
            if (hits[ref] >= required_overlap(shorter))
                out << candidate << ' ' << ref << ' ' << hits[ref] << ' ' << shorter << '\n';
            hits[ref] = 0;
        }
    }
    return (known.bad() || candidates_in.bad() || !out) ? 2 : 0;
}

int main(int argc,char** argv) {
    if(argc == 5 && string(argv[1]) == "--reference")
        return compare_references(argv[2], argv[3], argv[4]);
    if(argc!=3) return 2;
    ifstream in(argv[1]); ofstream out(argv[2]);
    if(!in || !out) return 2;
    vector<pair<Hash,Id>> entries;
    vector<vector<Id>> docs;
    string line;
    while(getline(in,line)){
        Id id=docs.size(); docs.emplace_back();
        auto grams = five_grams(line);
        if(grams.size()>=20) for(Hash h:grams) entries.emplace_back(h,id);
    }
    sort(entries.begin(),entries.end());
    vector<Id> starts, postings;
    postings.reserve(entries.size());
    for(size_t j=0;j<entries.size();++j) {
        if(j==0 || entries[j].first!=entries[j-1].first) starts.push_back(j);
        docs[entries[j].second].push_back(starts.size()-1);
        postings.push_back(entries[j].second);
    }
    starts.push_back(entries.size());
    vector<pair<Hash,Id>>().swap(entries);
    vector<Id> seen(docs.size(),UINT32_MAX);
    size_t matched=0;
    for(Id i=0;i<docs.size();++i) {
        const auto& a=docs[i];
        if(a.empty()) continue;
        const size_t required=required_overlap(a.size());
        auto keys=a;
        const size_t prefix=a.size()-required+1;
        auto rare_first=[&](Id u,Id v){
            return make_pair(starts[u+1]-starts[u],u)<make_pair(starts[v+1]-starts[v],v);
        };
        partial_sort(keys.begin(),keys.begin()+prefix,keys.end(),rare_first);
        // A qualifying pair must share at least one of these prefix keys.
        for(size_t k=0;k<prefix;++k) {
            Id key=keys[k];
            for(Id p=starts[key];p<starts[key+1];++p) {
                Id j=postings[p]; const auto& b=docs[j];
                if(b.size()<a.size() || (a.size()==b.size() && j<=i) || seen[j]==i) continue;
                seen[j]=i;
                size_t x=0,y=0,hits=0;
                while(x<a.size() && y<b.size() && hits+min(a.size()-x,b.size()-y)>=required){
                    if(a[x]<b[y]) ++x;
                    else if(a[x]>b[y]) ++y;
                    else {++hits;++x;++y;}
                    if(hits==required){out<<i<<' '<<j<<'\n';++matched;break;}
                }
            }
        }
    }
    cerr<<"unique abstracts "<<docs.size()<<", near pairs "<<matched<<'\n';
    return out?0:2;
}
