#!/usr/bin/env python3
"""centrality - Graph centrality: degree, betweenness, closeness, PageRank."""
import sys, json
from collections import defaultdict, deque

class Graph:
    def __init__(self):
        self.adj = defaultdict(set); self.nodes = set()
    def add_edge(self, u, v):
        self.adj[u].add(v); self.adj[v].add(u)
        self.nodes.update([u, v])

def degree_centrality(g):
    n = len(g.nodes)
    return {v: len(g.adj[v])/(n-1) for v in g.nodes}

def closeness_centrality(g):
    result = {}
    for s in g.nodes:
        dist = {s: 0}; q = deque([s])
        while q:
            u = q.popleft()
            for v in g.adj[u]:
                if v not in dist: dist[v] = dist[u]+1; q.append(v)
        total = sum(dist.values())
        result[s] = (len(dist)-1)/total if total > 0 else 0
    return result

def betweenness_centrality(g):
    bc = {v: 0.0 for v in g.nodes}
    for s in g.nodes:
        stack = []; pred = {v: [] for v in g.nodes}
        sigma = {v: 0 for v in g.nodes}; sigma[s] = 1
        dist = {v: -1 for v in g.nodes}; dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft(); stack.append(u)
            for v in g.adj[u]:
                if dist[v] < 0: dist[v] = dist[u]+1; q.append(v)
                if dist[v] == dist[u]+1:
                    sigma[v] += sigma[u]; pred[v].append(u)
        delta = {v: 0.0 for v in g.nodes}
        while stack:
            w = stack.pop()
            for v in pred[w]:
                delta[v] += (sigma[v]/sigma[w])*(1+delta[w])
            if w != s: bc[w] += delta[w]
    n = len(g.nodes)
    for v in bc: bc[v] /= ((n-1)*(n-2)) if n > 2 else 1
    return bc

def pagerank(g, damping=0.85, iters=50):
    n = len(g.nodes); nodes = list(g.nodes)
    pr = {v: 1/n for v in nodes}
    for _ in range(iters):
        new_pr = {}
        for v in nodes:
            s = sum(pr[u]/len(g.adj[u]) for u in g.adj[v] if len(g.adj[u]) > 0)
            new_pr[v] = (1-damping)/n + damping*s
        pr = new_pr
    return pr

def main():
    g = Graph()
    for u,v in [(0,1),(0,2),(1,2),(1,3),(2,3),(3,4),(4,5),(5,6),(4,6)]:
        g.add_edge(u,v)
    print("Centrality measures\n")
    for name, fn in [("Degree", degree_centrality), ("Closeness", closeness_centrality),
                      ("Betweenness", betweenness_centrality), ("PageRank", pagerank)]:
        c = fn(g)
        top = sorted(c.items(), key=lambda x:-x[1])[:3]
        print(f"  {name:12s}: top={[(v,round(s,3)) for v,s in top]}")

if __name__ == "__main__":
    main()
