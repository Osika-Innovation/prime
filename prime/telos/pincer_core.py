"""PROJECT TELOS — Core Temporal Pincer, Multiresolution Milestone Hierarchy & Behavioral Return Jets.

Implements clean, CPU-only causal mathematics connecting Replicator/#618/#619/#620
to executable planning and behavioral monitoring inside PRIME:

  1. `TemporalPincerPlanner`:
     - Causal Forward reachability R^+(s_0) from actual present capabilities/resources.
     - Causal Backward viability V^-(G) from intended goal requirements.
     - Meeting Seam S = R^+ cap V^- discovering optimal intermediate milestones
       with full operation, frontier memory, and intersection-cost accounting.
     - Strictly causal: zero retrocausal oracle, zero access to unseen future state.

  2. `MilestoneHierarchy` & `RefinementDiagnosis`:
     - 5-level projection tower: VISION -> CAPABILITIES -> MILESTONES -> COMPONENTS -> ACTIONS.
     - Formal distinction between:
         REFINE_VALID_PLAN, CORRECT_INVALID_PLAN, DISCOVER_MISSING_CAPABILITY,
         REPRESENTATIONAL_OBSTRUCTION, and GOAL_CHANGE.
     - Explicitly models projections as a lax inverse system rather than assuming
       every milestone DAG is a p-adic group tower.

  3. `BehavioralReturnJetMonitor`:
     - Extends #620 return-jet law F^12 = -I + 9B (B = F^2 mod 3) into behavioral space:
         d_n = Phi(s_{n+T}) - Phi(s_n), normalized tangent jet coherence rho_jet.
     - Separates structural persistent drift from zero-mean stochastic noise, detects
       hidden periodic recurrences via FFT power, and determines the minimal integer
       quantization scale k_crack via #618 `multiresolution_kernel_tower`.

Pure Python 3 stdlib + NumPy, `-W error` clean, zero cross-repo imports.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import heapq
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from prime.plato.kernel_observer import multiresolution_kernel_tower


def _r(v: float, digits: int = 6) -> float:
    fv = float(v)
    if not math.isfinite(fv):
        return 0.0
    rv = round(fv, digits)
    return 0.0 if rv == 0.0 else rv


# =============================================================================
# 1. Causal Temporal Pincer over Capabilities & Task Graphs
# =============================================================================


@dataclass(frozen=True)
class TaskNode:
    """Typed capability-transition node inside a deterministic task/milestone DAG."""

    node_id: str
    prereqs: Tuple[str, ...]
    cost: float = 1.0
    resource_req: float = 1.0
    risk: float = 0.0
    value: float = 1.0
    level: str = "MILESTONES"
    reversible: bool = True
    available: bool = True
    provides_skill: Optional[str] = None
    requires_skill: Optional[str] = None


@dataclass(frozen=True)
class PincerTrace:
    """Auditable search, memory, and seam trace for any Temporal Pincer planning run."""

    reachable_forward: FrozenSet[str]
    viable_backward: FrozenSet[str]
    meeting_seam: FrozenSet[str]
    selected_plan: Tuple[str, ...]
    plan_cost: float
    plan_success_prob: float
    goal_reached: bool
    forward_ops: int
    backward_ops: int
    seam_intersect_ops: int
    total_ops: int
    explored_states: int
    peak_frontier_memory: int
    blocked_nodes: Tuple[str, ...]
    cycle_nodes: Tuple[str, ...]
    critical_bottleneck_nodes: Tuple[str, ...]
    redundant_nodes: Tuple[str, ...]
    obstruction_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reachable_forward_count": len(self.reachable_forward),
            "viable_backward_count": len(self.viable_backward),
            "meeting_seam": sorted(self.meeting_seam),
            "selected_plan": list(self.selected_plan),
            "plan_cost": _r(self.plan_cost, 4),
            "plan_success_prob": _r(self.plan_success_prob, 6),
            "goal_reached": bool(self.goal_reached),
            "forward_ops": int(self.forward_ops),
            "backward_ops": int(self.backward_ops),
            "seam_intersect_ops": int(self.seam_intersect_ops),
            "total_ops": int(self.total_ops),
            "explored_states": int(self.explored_states),
            "peak_frontier_memory": int(self.peak_frontier_memory),
            "blocked_nodes": list(self.blocked_nodes),
            "cycle_nodes": list(self.cycle_nodes),
            "critical_bottleneck_nodes": list(self.critical_bottleneck_nodes),
            "redundant_nodes": list(self.redundant_nodes),
            "obstruction_reason": self.obstruction_reason,
        }


class TaskGraph:
    """Explicit causal capability-dependency graph supporting forward, backward, and pincer queries."""

    def __init__(self, nodes: Sequence[TaskNode]) -> None:
        self.nodes: Dict[str, TaskNode] = {nd.node_id: nd for nd in nodes}
        self.children: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for nd in nodes:
            for pre in nd.prereqs:
                if pre in self.children:
                    self.children[pre].append(nd.node_id)

    def detect_cycles(self) -> List[str]:
        """Standard Kahn topological sweep returning all nodes trapped in cycles."""
        indeg: Dict[str, int] = {nid: 0 for nid in self.nodes}
        for nd in self.nodes.values():
            for pre in nd.prereqs:
                if pre in self.nodes:
                    indeg[nd.node_id] += 1
        q: deque[str] = deque(sorted(nid for nid, d in indeg.items() if d == 0))
        visited: Set[str] = set()
        while q:
            u = q.popleft()
            visited.add(u)
            for v in sorted(self.children.get(u, ())):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return sorted(set(self.nodes.keys()) - visited)


class TemporalPincerPlanner:
    """Minimal strictly causal Forward + Backward + Meeting Seam planner."""

    @staticmethod
    def _effective_cost(
        nd: TaskNode,
        known_skills: FrozenSet[str],
        discovered_shortcuts: Dict[str, float],
    ) -> float:
        base = float(nd.cost)
        if nd.node_id in discovered_shortcuts:
            base *= float(discovered_shortcuts[nd.node_id])
        if nd.requires_skill and nd.requires_skill in known_skills:
            base *= 0.6
        return max(0.05, base)

    def forward_reachability(
        self,
        graph: TaskGraph,
        *,
        present_done: FrozenSet[str],
        known_skills: FrozenSet[str] = frozenset(),
        resource_budget: float = 1e9,
        discovered_shortcuts: Optional[Dict[str, float]] = None,
        goal_nodes: Optional[FrozenSet[str]] = None,
        early_stop_on_goals: bool = True,
    ) -> Dict[str, Any]:
        """Causal forward BFS/Dijkstra from present verified state R^+(s_0)."""
        shortcuts = discovered_shortcuts or {}
        ops = 0
        dist: Dict[str, float] = {}
        parent: Dict[str, Optional[str]] = {}
        pq: List[Tuple[float, str]] = []
        blocked: Set[str] = set()

        for nid in sorted(present_done):
            if nid in graph.nodes:
                dist[nid] = 0.0
                parent[nid] = None
                heapq.heappush(pq, (0.0, nid))

        # Also seed root tasks whose prerequisites are empty or already in present_done
        for nid, nd in sorted(graph.nodes.items()):
            ops += 1
            if nid in dist:
                continue
            if not nd.available:
                blocked.add(nid)
                continue
            if all(p in present_done for p in nd.prereqs):
                c = self._effective_cost(nd, known_skills, shortcuts)
                if c <= resource_budget:
                    dist[nid] = c
                    parent[nid] = None
                    heapq.heappush(pq, (c, nid))

        peak_mem = len(pq)
        explored = 0
        settled: Set[str] = set()
        goals = set(goal_nodes or ())

        while pq:
            peak_mem = max(peak_mem, len(pq) + len(settled))
            d_u, u = heapq.heappop(pq)
            if u in settled:
                continue
            settled.add(u)
            explored += 1
            if early_stop_on_goals and goals and goals.issubset(settled):
                break
            for v in sorted(graph.children.get(u, ())):
                ops += 1
                nd_v = graph.nodes[v]
                if not nd_v.available:
                    blocked.add(v)
                    continue
                if nd_v.requires_skill and nd_v.requires_skill not in known_skills:
                    # Still might be provided by an already-settled predecessor providing that skill
                    skill_providers = {
                        graph.nodes[s].provides_skill
                        for s in settled
                        if graph.nodes[s].provides_skill
                    }
                    if nd_v.requires_skill not in skill_providers:
                        blocked.add(v)
                        continue
                if any(p not in settled for p in nd_v.prereqs):
                    continue
                cand = d_u + self._effective_cost(nd_v, known_skills, shortcuts)
                if cand <= resource_budget and (v not in dist or cand < dist[v]):
                    dist[v] = cand
                    parent[v] = u
                    heapq.heappush(pq, (cand, v))

        return {
            "dist": dist,
            "parent": parent,
            "reachable": frozenset(dist.keys()),
            "blocked": tuple(sorted(blocked)),
            "ops": int(ops),
            "explored": int(explored),
            "peak_mem": int(peak_mem),
        }

    def backward_viability(
        self,
        graph: TaskGraph,
        *,
        goal_nodes: FrozenSet[str],
        present_done: FrozenSet[str] = frozenset(),
        early_stop_at_present: bool = False,
    ) -> Dict[str, Any]:
        """Causal backward viability cone V^-(G): all necessary & viable prerequisite states."""
        ops = 0
        viable: Set[str] = set()
        blocked: Set[str] = set()
        q: deque[str] = deque(sorted(g for g in goal_nodes if g in graph.nodes))
        peak_mem = len(q)
        explored = 0

        while q:
            peak_mem = max(peak_mem, len(q) + len(viable))
            v = q.popleft()
            if v in viable:
                continue
            nd_v = graph.nodes[v]
            ops += 1
            if not nd_v.available:
                blocked.add(v)
                continue
            viable.add(v)
            explored += 1
            if early_stop_at_present and v in present_done:
                continue
            for p in sorted(nd_v.prereqs):
                ops += 1
                if p in graph.nodes and p not in viable:
                    q.append(p)

        return {
            "viable": frozenset(viable),
            "blocked": tuple(sorted(blocked)),
            "ops": int(ops),
            "explored": int(explored),
            "peak_mem": int(peak_mem),
        }

    def solve_pincer(
        self,
        graph: TaskGraph,
        *,
        present_done: FrozenSet[str],
        goal_nodes: FrozenSet[str],
        known_skills: FrozenSet[str] = frozenset(),
        resource_budget: float = 1e9,
        discovered_shortcuts: Optional[Dict[str, float]] = None,
    ) -> PincerTrace:
        """Compute Forward R^+(s_0), Backward V^-(G), and pruned Meeting Seam S = R^+ cap V^-."""
        shortcuts = discovered_shortcuts or {}
        cycles = tuple(graph.detect_cycles())
        # Prune backward viability FIRST on small backward cone, then run forward restricted to viable!
        bwd = self.backward_viability(graph, goal_nodes=goal_nodes, present_done=present_done)
        viable = set(bwd["viable"])

        # Filtered forward expansion over viable seam (charging explicit intersection checks)
        ops_fwd = 0
        ops_seam = len(viable)
        dist: Dict[str, float] = {}
        pq: List[Tuple[float, str]] = []
        blocked: Set[str] = set(bwd["blocked"])

        for nid in sorted(present_done & viable):
            dist[nid] = 0.0
            heapq.heappush(pq, (0.0, nid))

        for nid in sorted(viable):
            ops_fwd += 1
            if nid in dist:
                continue
            nd = graph.nodes[nid]
            if not nd.available:
                blocked.add(nid)
                continue
            if all(p in present_done for p in nd.prereqs):
                c = self._effective_cost(nd, known_skills, shortcuts)
                if c <= resource_budget:
                    dist[nid] = c
                    heapq.heappush(pq, (c, nid))

        settled: Set[str] = set()
        explored = 0
        peak_mem = len(pq)
        while pq:
            peak_mem = max(peak_mem, len(pq) + len(settled) + len(viable))
            d_u, u = heapq.heappop(pq)
            if u in settled:
                continue
            settled.add(u)
            explored += 1
            for v in sorted(graph.children.get(u, ())):
                ops_seam += 1
                if v not in viable:
                    continue
                ops_fwd += 1
                nd_v = graph.nodes[v]
                if not nd_v.available:
                    blocked.add(v)
                    continue
                if any(p not in settled for p in nd_v.prereqs):
                    continue
                cand = d_u + self._effective_cost(nd_v, known_skills, shortcuts)
                if cand <= resource_budget and (v not in dist or cand < dist[v]):
                    dist[v] = cand
                    heapq.heappush(pq, (cand, v))

        reachable = frozenset(dist.keys())
        seam = frozenset(reachable & bwd["viable"])
        goal_reached = bool(goal_nodes and goal_nodes.issubset(seam))

        # Construct valid topological action plan inside the meeting seam
        plan_list: List[str] = []
        remaining = [nid for nid in sorted(seam) if nid not in present_done]
        done_sim = set(present_done)
        while remaining:
            ready = [
                nid
                for nid in remaining
                if all(p in done_sim for p in graph.nodes[nid].prereqs)
            ]
            if not ready:
                break
            nxt = min(ready, key=lambda x: (dist.get(x, 1e9), x))
            plan_list.append(nxt)
            done_sim.add(nxt)
            remaining.remove(nxt)

        total_cost = sum(self._effective_cost(graph.nodes[n], known_skills, shortcuts) for n in plan_list)
        success_prob = 1.0
        for n in plan_list:
            success_prob *= max(0.0, min(1.0, 1.0 - float(graph.nodes[n].risk)))

        # Critical bottleneck detection: frontier seam nodes blocking >= 2 downstream viable tasks
        bottlenecks = tuple(
            sorted(
                nid
                for nid in seam
                if nid not in present_done
                and sum(1 for c in graph.children.get(nid, ()) if c in viable) >= 2
            )
        )
        redundant = tuple(sorted(set(graph.nodes.keys()) - bwd["viable"] - set(present_done)))

        reason = ""
        if not goal_reached:
            if cycles and any(g in cycles or any(p in cycles for p in graph.nodes[g].prereqs) for g in goal_nodes):
                reason = "CYCLIC_DEPENDENCY_OBSTRUCTION"
            elif blocked:
                reason = "BLOCKED_OR_MISSING_PREREQUISITE"
            else:
                reason = "SEAM_GAP_OR_BUDGET_EXCEEDED"

        return PincerTrace(
            reachable_forward=reachable,
            viable_backward=bwd["viable"],
            meeting_seam=seam,
            selected_plan=tuple(plan_list),
            plan_cost=float(total_cost),
            plan_success_prob=float(success_prob),
            goal_reached=goal_reached,
            forward_ops=int(ops_fwd),
            backward_ops=int(bwd["ops"]),
            seam_intersect_ops=int(ops_seam),
            total_ops=int(ops_fwd + bwd["ops"] + ops_seam),
            explored_states=int(explored + bwd["explored"]),
            peak_frontier_memory=int(max(peak_mem, bwd["peak_mem"])),
            blocked_nodes=tuple(sorted(blocked)),
            cycle_nodes=cycles,
            critical_bottleneck_nodes=bottlenecks,
            redundant_nodes=redundant,
            obstruction_reason=reason,
        )


# =============================================================================
# 2. Multiresolution Milestone Hierarchy (5 Refinement Diagnoses)
# =============================================================================


MILESTONE_LEVELS: Tuple[str, ...] = (
    "VISION",
    "CAPABILITIES",
    "MILESTONES",
    "COMPONENTS",
    "ACTIONS",
)


class RefinementDiagnosis(str, Enum):
    REFINE_VALID_PLAN = "REFINE_VALID_PLAN"
    CORRECT_INVALID_PLAN = "CORRECT_INVALID_PLAN"
    DISCOVER_MISSING_CAPABILITY = "DISCOVER_MISSING_CAPABILITY"
    REPRESENTATIONAL_OBSTRUCTION = "REPRESENTATIONAL_OBSTRUCTION"
    GOAL_CHANGE = "GOAL_CHANGE"


class MilestoneHierarchy:
    """Explicit 5-resolution milestone projection tower with formal change diagnosis.

    Note on algebraic caveat:
      Projections pi_{k+1 -> k} satisfy monotone lax satisfaction (coarse satisfaction
      may remain invariant while finer components refine), NOT an automatic p-adic group
      inverse limit unless transition maps preserve exact group homomorphisms.
    """

    def __init__(self, projection_map: Dict[str, str], level_by_node: Dict[str, str]) -> None:
        self.projection_map = dict(projection_map)  # fine_node -> coarse_node
        self.level_by_node = dict(level_by_node)

    def project_to_coarse(self, node_ids: Sequence[str]) -> Tuple[str, ...]:
        """Project fine nodes upward to their canonical coarse parent anchors."""
        return tuple(sorted({self.projection_map.get(n, n) for n in node_ids}))

    def diagnose(
        self,
        *,
        prev_coarse_goal: Tuple[str, ...],
        new_coarse_goal: Tuple[str, ...],
        trace: PincerTrace,
        missing_skill: Optional[str] = None,
        cocycle_obstruction: bool = False,
    ) -> Dict[str, Any]:
        """Classify exact epistemic status of a planning transition across resolutions."""
        if tuple(sorted(prev_coarse_goal)) != tuple(sorted(new_coarse_goal)):
            diag = RefinementDiagnosis.GOAL_CHANGE
            invariant = False
        elif cocycle_obstruction or trace.cycle_nodes:
            diag = RefinementDiagnosis.REPRESENTATIONAL_OBSTRUCTION
            invariant = True
        elif missing_skill is not None:
            diag = RefinementDiagnosis.DISCOVER_MISSING_CAPABILITY
            invariant = True
        elif not trace.goal_reached or trace.blocked_nodes:
            diag = RefinementDiagnosis.CORRECT_INVALID_PLAN
            invariant = True
        else:
            diag = RefinementDiagnosis.REFINE_VALID_PLAN
            invariant = True

        return {
            "diagnosis": diag.value,
            "coarse_goal_invariant": bool(invariant),
            "coarse_projection": list(self.project_to_coarse(trace.selected_plan)),
            "is_lax_inverse_system": True,
            "automatic_padic_group_assumed": False,
        }


# =============================================================================
# 3. Behavioral Return-Jet Monitor (Temporal Extension of #620)
# =============================================================================


class BehavioralReturnJetMonitor:
    """Extends #620 return-jet lifting into temporal behavioral trajectories.

    Given vector states Phi(s_0), ..., Phi(s_N) in R^d and candidate cycle T:
      - Return defect: d_n = Phi(s_{n+T}) - Phi(s_n)
      - Jet direction coherence: rho_jet = ||mean(d_n / (||d_n|| + eps))|| in [0, 1]
        * High rho_jet (> 0.8) + small normalized curvature => persistent structural drift
        * Low rho_jet (< 0.4) => zero-mean stochastic perturbation
      - Minimal crack scale k_crack via quantized integer defect matrix fed into
        `multiresolution_kernel_tower` (#618) at modulus p.
    """

    @staticmethod
    def analyze(
        trajectory: Sequence[Sequence[float]],
        *,
        cycle_period_t: int = 8,
        prime: int = 3,
        quant_scale: int = 27,
    ) -> Dict[str, Any]:
        arr = np.asarray(trajectory, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] <= cycle_period_t + 1:
            raise ValueError("Trajectory length must exceed cycle_period_t + 1")

        defects = arr[cycle_period_t:] - arr[:-cycle_period_t]
        norms = np.linalg.norm(defects, axis=1, keepdims=True)
        nonzero_mask = (norms[:, 0] > 1e-12)
        if np.any(nonzero_mask):
            unit_jets = defects[nonzero_mask] / norms[nonzero_mask]
            mean_dir = np.mean(unit_jets, axis=0)
            rho_jet = float(np.linalg.norm(mean_dir))
        else:
            rho_jet = 0.0

        rms_defect = float(np.sqrt(np.mean(np.sum(defects * defects, axis=1))))
        norm_cv = float(np.std(norms[:, 0]) / max(1e-12, float(np.mean(norms[:, 0]))))

        # Hidden periodicity discovery via dominant FFT frequency of first scalar residual
        sig = arr[:, 0] - float(np.mean(arr[:, 0]))
        spec = np.abs(np.fft.rfft(sig))
        if len(spec) > 2:
            dom_bin = 1 + int(np.argmax(spec[1:]))
            est_period = float(arr.shape[0]) / float(dom_bin)
        else:
            est_period = float(cycle_period_t)

        # Quantize mean defects to integers and find minimal observable crack scale k_crack mod p^k
        d_dim = arr.shape[1]
        mean_vec = np.mean(defects, axis=0)
        q_row = [int(round(float(x) * float(quant_scale))) for x in mean_vec]
        # Construct square diag matrix of defect scales so kernel_profile_mod_pk probes exact divisibility
        q_mat = [[q_row[i] if i == j else 0 for j in range(d_dim)] for i in range(d_dim)]
        if any(q_row):
            tower = multiresolution_kernel_tower(q_mat, prime, max_k=6, true_rank_q=d_dim, stop_on_zero_delta=False)
            k_crack = 6
            for lv in tower["levels"]:
                if int(lv["Delta_K_total"]) < d_dim:
                    k_crack = int(lv["k"])
                    break
        else:
            k_crack = 0

        if rms_defect < 1e-9:
            regime = "EXACT_CLOSED_CYCLE"
        elif rho_jet >= 0.80:
            regime = "STRUCTURAL_RECURRING_DRIFT"
        elif rho_jet <= 0.45:
            regime = "ACCIDENTAL_STOCHASTIC_NOISE"
        else:
            regime = "MIXED_TRANSIENT_DEFECT"

        return {
            "cycle_period_T": int(cycle_period_t),
            "prime": int(prime),
            "rms_return_defect": _r(rms_defect, 6),
            "jet_direction_coherence": _r(rho_jet, 6),
            "defect_norm_cv": _r(norm_cv, 6),
            "fft_estimated_period": _r(est_period, 3),
            "quantized_k_crack": int(k_crack),
            "regime": regime,
            "arithmetic_trace_conservation_assumed": False,
        }
