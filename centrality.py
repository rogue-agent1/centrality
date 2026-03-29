#!/usr/bin/env python3
"""centrality - Graph centrality: degree, betweenness, closeness, PageRank."""
import sys, argparse, json, collections, math

class Graph:
    def __init__(self): self.adj = collections.defaultdict(set); self.nodes = set()
    def add_edge(self, u, v): self.adj[u].add(v); self.adj[v].add(u); self.nodes.update([u,v])

def degree_centrality(g):
    n = len(g.nodes) - 1
    return {v: len(g.adj[v])/n if n else 0 for v in g.nodes}

def closeness_centrality(g):
    result = {}
    for src in g.nodes:
        dist = {src: 0}; q = collections.deque([src])
        while q:
            u = q.popleft()
            for v in g.adj[u]:
                if v not in dist: dist[v] = dist[u]+1; q.append(v)
        total = sum(dist.values())
        result[src] = (len(dist)-1)/total if total else 0
    return result

def betweenness_centrality(g):
    bc = {v: 0.0 for v in g.nodes}
    for s in g.nodes:
        S = []; P = {v: [] for v in g.nodes}
        sigma = {v: 0 for v in g.nodes}; sigma[s] = 1
        d = {v: -1 for v in g.nodes}; d[s] = 0
        Q = collections.deque([s])
        while Q:
            v = Q.popleft(); S.append(v)
            for w in g.adj[v]:
                if d[w] < 0: Q.append(w); d[w] = d[v]+1
                if d[w] == d[v]+1: sigma[w] += sigma[v]; P[w].append(v)
        delta = {v: 0.0 for v in g.nodes}
        while S:
            w = S.pop()
            for v in P[w]: delta[v] += (sigma[v]/sigma[w])*(1+delta[w])
            if w != s: bc[w] += delta[w]
    n = len(g.nodes)
    for v in bc: bc[v] /= ((n-1)*(n-2)) if n > 2 else 1
    return bc

def pagerank(g, d=0.85, iterations=100):
    n = len(g.nodes); rank = {v: 1/n for v in g.nodes}
    for _ in range(iterations):
        new_rank = {}
        for v in g.nodes:
            incoming = sum(rank[u]/len(g.adj[u]) for u in g.adj[v] if g.adj[u])
            new_rank[v] = (1-d)/n + d*incoming
        rank = new_rank
    return {v: round(r, 6) for v, r in rank.items()}

def main():
    p = argparse.ArgumentParser(description="Graph centrality")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        g = Graph()
        edges = [(0,1),(0,2),(1,2),(1,3),(2,3),(3,4),(4,5),(4,6),(5,6)]
        for u,v in edges: g.add_edge(u,v)
        metrics = {"degree": degree_centrality(g), "closeness": closeness_centrality(g),
                   "betweenness": betweenness_centrality(g), "pagerank": pagerank(g)}
        for name, vals in metrics.items():
            top = sorted(vals.items(), key=lambda x: -x[1])[:3]
            print(f"{name:12s}: top3 = {[(n, round(v,4)) for n,v in top]}")
    else: p.print_help()
if __name__ == "__main__": main()
