# cachelease — 并行容器构建器的缓存租用机制

给一个并行容器构建器加上一层**缓存租用（cache leasing）**：缓存键同时提交
“阶段输入”和“上游阶段的结果键”；同分支的新构建会让旧构建的发布结果贬值，
但旧构建仍在运行的子阶段可能还在读层。为此，**构建图调度、结果发布、磁盘回收
三个子系统共享同一套显式引用规则**，任何一层在仍被租用或发布时都不会被回收；
盘满时按策略淘汰“便宜可重算”的层，缺失的层由构建器确定性重算。

纯 Python 标准库实现（Python ≥ 3.11），无第三方依赖；测试用 `unittest`
（pytest 也可直接收集）。

---

## 1. 核心引用规则

所有层的生命周期由 `cachelease.store.LayerStore` 这一个权威对象管理。一个层
只有在**引用集合为空**时才是 GC 候选。引用有三种硬引用 + 一个非引用索引：

| 引用 | 持有者标识 | 何时获取 | 何时释放 | 保护什么 |
|---|---|---|---|---|
| **读租约** `read:<build>:<stage>` | 正在执行的阶段 | 阶段函数运行前，与缓存键解析**原子地**完成 | 阶段结束的 `finally`（成功/失败/取消） | 该阶段正在读取的每个上游层 |
| **构建租约** `build:<build>` | 整个构建 | 每个进入构建足迹的层（新产出或缓存命中）立约 | 构建到达终态后 `release_owner(build)` | 构建 DAG 中所有已解析的层，包括阶段间隙 |
| **发布引用** `publication:<branch>@r<rev>` | 分支当前根 | 构建成功后 `PublicationManager` 原子换指针 | 同分支更新修订时被旧指针替换；旧引用随即消失 | 分支当前发布的根层 |
| 缓存键索引 `ck1:... → layer_id` | —— | 层写入时登记 | GC 淘汰层时删除对应键 | **不是硬引用**：只是查找提示；键在而层不在 = 缓存未命中 → 重算 |

关键不变量：

1. **解析即租用**：`LayerStore.resolve_key(key, owner)` 在同一把锁内完成
   “查键 → 确认 blob 存在 → 加租约 → 更新最近访问”，GC 也在同一把锁内枚举和
   删除，因此不存在“查到了但还没租约就被 GC 删掉”的窗口。
2. **GC 只删零引用层**：`gc()` 对每个层检查租约集合与发布指针；策略只负责
   候选集的淘汰顺序，删除前再次检查引用。
3. **发布带修订栅栏**：`publish(branch, layer, revision)` 拒绝
   `revision < 当前修订` 的晚到发布（`StalePublication`）。新构建发布后，
   旧分支根失去发布引用；但旧构建自身的租约（含其在跑子阶段的读租约）仍保护
   这些层，直到旧构建结束/取消。
4. **取消只释放本构建的租约**：`handle.cancel()` 设置协作取消事件；未调度的
   阶段标记 cancelled，运行中的阶段通过 `StageContext.cancel_event` 感知；
   每个阶段的读租约在其 `finally` 释放，构建租约在终态统一释放。别的构建
   持有的租约完全不受影响。

这正好覆盖题目描述的场景：**新构建让旧构建失去发布价值，但旧构建的子阶段还
在读层** —— 发布引用可以先换走，读/构建租约继续兜底，GC 看到的是统一的引用
计数。

---

## 2. 缓存键：输入 + 上游结果的传递性提交

```
cache_key = "ck1:" + sha256(
    域分隔符 + stage.name
  + "recipe=" + 步骤配方/命令身份
  + 对 sorted(阶段输入) 的 name=fingerprint(value)
  + 对 sorted(上游阶段) 的 dep_name=upstream_cache_key
)[:32]
```

- 输入可以是 `bytes`（文件内容）、`str`、标量或可 JSON 化的结构；映射按
  键排序后哈希，插入顺序不影响键。
- 上游传入的是**上游的缓存键**，而上游键本身已经提交了它的输入和它的上游键，
  所以底部输入变化会沿 DAG 传递到所有后代键；未变化的分支（如 `base`、
  `deps`）键不变，继续命中。
- `rebuild_cost`（重建代价）是回收策略的元数据，**不进入缓存键**：代价估计
  变化不应使内容缓存失效。

示例（`tests/test_hashing_graph.py`）：源版本 `v1→v2` 时，`base` 键不变，
`src` 键变化，即使 `app` 自己的输入完全没变，它的键也因上游 `src` 键变化而
变化。

---

## 3. 构建图与并行调度

- `StageSpec(name, fn, inputs, deps, recipe, cost, kind)` 描述一个容器步骤
  （`fn(ctx) -> bytes` 返回该步骤产出的层载荷；真实实现里这里会执行
  `RUN`/拷贝并导出 layer tar）。
- `BuildGraph` 做 DAG 校验（未知依赖、自环、环、多 sink 需显式 `root`），
  Kahn 拓扑排序且同层按名字排序，保证确定性。
- `Builder` 持有一个共享 `ThreadPoolExecutor`（默认 `min(32, cpu+4)`）和
  每个构建一个轻量**驱动线程**：驱动按拓扑序把“依赖全部成功且未取消”的就绪
  阶段提交到线程池；阶段完成后通过 `Condition` 唤醒驱动。工作线程**从不阻塞
  等待其他阶段**，因此池大小不会因 DAG 依赖而死锁。
- 同一构建内独立阶段真正并行（测试用两个各 sleep 0.25s 的慢阶段验证
  `max_active ≥ 2` 且总耗时 < 0.45s）。
- 失败隔离：一个阶段失败 → 构建 `failed`，下游标记 `skipped`，不发布；
  取消优先于成功判定；所有路径都会释放租约。

---

## 4. 结果发布

`PublicationManager` 包装 store 的发布原语并记录发布历史。成功构建把
`BuildGraph.root_name()`（唯一 sink 或显式 `root`）的层发布到
`BuildRequest.branch` + `revision`。同分支修订单调递增；晚到的旧构建发布会被
栅栏拒绝，构建结果状态为 `stale`，分支指针停留在新修订上。

`tests/test_publication_fencing.py` 复现完整叙事：旧构建的 `app` 阶段被门
闸挡住、正持有旧 `src` 层的读租约时，新构建（revision 2）完成并发布；此时
强制 GC 不能删旧链层、却能回收新构建已无引用的中间层；放开旧门闸后旧构建
以 `stale` 收场且指针不回退，旧租约释放后其专属层才被回收，而新发布根始终
存活。

---

## 5. 磁盘回收与两种策略

`LayerStore` 是磁盘上的内容寻址仓库：

```
<root>/objects/ab/<sha256(content)>      # 层 blob（按内容哈希分桶）
<root>/tmp/                              # 原子写临时文件
<root>/meta.json                         # 层元数据 / 键索引 / 发布指针（原子替换）
```

- 逻辑配额 `capacity_bytes`（测试用极小值确定性地模拟盘满；写盘走
  `tempfile + fsync + os.replace` 原子发布）。
- `put_layer` 发现 `used + size > capacity` 时先用 store 默认策略跑一次
  `gc(needed_bytes=差额)`；若所有层都被租用/发布、仍不够，则抛
  `DiskFullError`（不写半成品）。
- `gc(policy, needed_bytes=...)` 只枚举零引用候选，按策略排序并用
  `_take_until` 选到满足空间需求为止，返回 `GCReport`（受害者、被清键、
  释放字节、受保护数量/字节、缺口）。

两种策略（`cachelease/policies.py`）：

- **LRU** `LRUPolicy`：按 `(last_accessed, access_count, layer_id)` 升序，
  最久未访问先回收。访问发生在 `resolve_key` 命中和显式 `touch`。
- **重建代价感知** `CostAwarePolicy`：按
  `(rebuild_cost 升序, size 降序, last_accessed 升序, layer_id)` 排序 ——
  先淘汰“重算便宜”的层，同代价时优先淘汰大层（单次释放更多空间），最近访问
  仅作末位 tie-break。这就是“盘满时允许重算便宜层”的落地规则。

被淘汰的键从索引删除并记入 `store.evicted_keys`；之后构建解析到未命中会重新
执行阶段，`Builder` 把这类执行计为 `recomputes` 并累加 `recompute_cost`
（按 `StageSpec.cost`），重算产出确定性内容时 `layer_id` 与原来一致（内容
寻址去重）。

---

## 6. 对比实验与结果

### 6.1 运行

```bash
# 全部 37 个测试（约 5.5s，含并发场景；已连续 5 轮 + 30 次场景压力无失败）
bash scripts/run_tests.sh
# 或：python3 -m unittest discover -s tests -v

# 取消/GC 安全场景演示（两种策略各跑一遍，打印引用持有者与 PASS/FAIL）
python3 -m cachelease demo

# LRU vs 重建代价对比（脚本化分支切换序列 + 两个确定性陷阱）
python3 -m cachelease benchmark
python3 -m cachelease benchmark --json
```

### 6.2 确定性陷阱（策略差异的最小复现）

构造两个候选层：`expensive`（重建代价 100，t=0 创建后再未访问）与 `cheap`
（重建代价 1，t=10 创建、t=15 再次读取刷新）；一次需要 100 字节的压力回收
只淘汰一个层，随后工作负载同时需要两层：

```
[lru       ] victim=['key-expensive'] -> 未来需求重算代价 = 100
[cost-aware] victim=['key-cheap']     -> 未来需求重算代价 =   1
```

同样的陷阱走**真实 Builder 调度与重算记账**
（`run_builder_trap_comparison`，测试 `test_policy_comparison.py` 断言）：

```
policy=lru        victim=expensive -> replay recomputed 1 stage(s), recompute_cost=100
policy=cost-aware victim=cheap     -> replay recomputed 1 stage(s), recompute_cost=1
Verdict: cost-aware reclamation incurred lower recompute cost (100 vs 1 cost units).
```

含义：LRU 只看时间，会在一次容量压力下丢掉“很久没用但重建极贵”的编译层；
代价感知策略主动牺牲便宜层，把昂贵层留在盘上，用 1 个代价单位的重算替代
100 个。代价感知的代价是可能更频繁地重算小层 —— 基准序列里两者的命中/重算
计数需要按工作负载权衡，这正是把两种策略都实现、可注入、可 A/B 的原因。

### 6.3 8 构建分支切换序列（真实 Builder + 配额 5200 字节）

序列在 `main`/`dev` 两分支间切换、源内容在 `src-v1/src-v2/dev-a/dev-b`
间变化（修订号单调递增以避开发布栅栏，内容回退使旧键可复用或需重算）：

```
metric                                     LRU        cost-aware
builds succeeded                             8                 8
stage cache hits                            14                14
stage executions                            26                26
recomputed stages                            9                 9
total execution cost                     194.0             194.0
recompute cost                            67.5              67.5
layers evicted                              18                18
bytes evicted                            12000             12000
GC passes                                   18                12
```

在这个配额极紧、每轮写入都迫使整条旧修订链循环的工作负载上，两种策略最终
淘汰的层集合相同（只是淘汰次序/GC 次数不同），聚合重算代价一致；策略的
**决策性差异**由 6.2 的隔离陷阱精确展示。这也是为什么测试同时保留
store 级策略单测、Builder 级陷阱和完整序列三类验证。

### 6.4 并发取消安全场景（`python -m cachelease demo` 摘录）

两个构建共享同一个 `base` 层（相同阶段输入 → 相同缓存键 → 相同
`layer_id`）；各自的慢终端阶段在门闸内阻塞并持有读租约。取消 A 并等待其
租约全部释放后，在 B 仍阻塞时执行全量 GC 扫描：

```
build-A terminated with status=cancelled
at GC time base holders=['build:build-B', 'read:build-B:slow_b']
GC(lru) victims=['<a_side 专属层>'] protected=2
  [PASS] shared base layer survived GC while B ran
  [PASS] cancelled build's exclusive a_side layer reclaimed
  [PASS] build-B's b_side layer survived
build-B terminated with status=succeeded
final GC victims=[<base>, <b_side>]   # B 结束、构建租约释放后才成为候选
  [PASS] B published root survived final GC
ALL DEMO CHECKS PASSED
```

该场景在 `tests/test_cancel_gc_safety.py` 中对 LRU 与 cost-aware 各断言
一遍；另有 30 次重复压力运行零失败。

---

## 7. 代码地图

```
cachelease/
  hashing.py       # 输入指纹 + 缓存键（含上游键的传递性提交）
  errors.py        # GraphError / DiskFullError / StalePublication / BuildCancelled ...
  store.py         # LayerStore：内容寻址磁盘仓库、租约注册表、发布指针、GC 权威
  policies.py      # EvictionPolicy / LRUPolicy / CostAwarePolicy
  graph.py         # StageSpec / StageContext / BuildGraph / BuildRequest
  publication.py   # PublicationManager：修订栅栏与发布历史
  builder.py       # Builder：线程池 + 驱动线程调度、取消、租约接线、指标
  workload.py      # 容器式 DAG 工厂（base→deps→copy_src→build_app→package）、并行 fan-out
  scenarios.py     # 取消+GC 安全的可复用场景（测试与 CLI demo 共用）
  benchmark.py     # LRU vs 代价回收：确定性陷阱 + Builder 级陷阱 + 序列对比
  cli.py           # `python -m cachelease demo|benchmark [--json]`
  util.py          # FakeClock / IdGenerator
tests/             # 37 个 unittest（hashing/graph、store/lease/GC、builder、
                   #   取消安全、发布栅栏、策略对比、CLI）
scripts/run_tests.sh
```

## 8. 最小 API 用法

```python
from cachelease import (
    LayerStore, Builder, BuildRequest, BuildGraph, StageSpec,
    LRUPolicy, CostAwarePolicy,
)

store = LayerStore("/var/cache/container-layers", capacity_bytes=20 * 1024**3,
                   default_policy=CostAwarePolicy())
builder = Builder(store, max_workers=8)

graph = BuildGraph(root="app")
graph.add(StageSpec("base", fn=lambda ctx: b"<base layer tar>", inputs={"image": "base:26.11"}, cost=2.0))
graph.add(StageSpec("app", fn=run_docker_build_step, inputs={"source": source_bytes},
                   deps=("base",), recipe="dockerfile@3", cost=20.0))

handle = builder.start(BuildRequest(graph=graph, branch="main", revision=42))
# ... 任意时刻：handle.cancel() 协作取消 ...
result = handle.wait(timeout=3600)
print(result.status, result.root_layer_id, builder.metrics.snapshot())
builder.shutdown()
```

接入真实容器构建时，只需把 `StageSpec.fn` 换成实际步骤（执行构建命令、导出
文件系统层为字节流），并把实测耗时填入 `cost`（或在阶段完成后用
`StageOutcome.duration` 校准代价）；租约、键、发布与回收规则无需改动。

## 9. 设计边界与注意事项

- Python 线程无法强杀：取消是**协作式**的，长阶段应轮询
  `StageContext.cancel_event`（测试中的门闸阶段即如此）；不响应取消的阶段
  会跑完，但构建终态仍记为 `cancelled` 且不发布。
- 层载荷在本交付中是确定性模拟字节（嵌入缓存键并填充到声明大小），用于精确
  验证引用与回收逻辑；存储格式本身是通用内容寻址 blob，可直接承载真实 layer
  tar/OCI 层。
- 租约是进程内运行时引用（不写入 `meta.json`）：进程重启意味着所有构建已
  终止，重启后只恢复层、键索引与发布指针（已验证可重开读取）。
- 容量是逻辑配额；`put_layer` 对真实磁盘 ENOSPC 也会让写临时文件/替换失败
  并清理临时文件，不会留下半成品。
