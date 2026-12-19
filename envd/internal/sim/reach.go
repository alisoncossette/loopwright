// Package sim implements a vectorized two-link planar reaching task.
//
// The dynamics, observation layout and reward must stay numerically identical
// to loopwright/envs/reach.py. tests/test_envd_parity.py enforces this.
package sim

import (
	"errors"
	"math"
	"math/rand"
)

const (
	L1        = 0.5  // upper link length (m)
	L2        = 0.5  // lower link length (m)
	MaxDQ     = 0.1  // max joint change per step (rad)
	SuccessR  = 0.05 // success radius (m)
	Horizon   = 50   // steps per episode
	ObsDim    = 9
	ActDim    = 2
	ActCost   = 0.01
	SuccessRw = 1.0
)

// Reach holds N independent environment instances.
type Reach struct {
	N      int
	Q      [][2]float64 // joint angles
	Target [][2]float64
	T      []int
	EpRet  []float64
	rng    *rand.Rand
}

// StepResult is what one vectorized step returns. Finished episodes are
// auto-reset; Obs holds the first observation of the new episode for those.
type StepResult struct {
	Obs      [][]float64 `json:"obs"`
	Reward   []float64   `json:"reward"`
	Done     []bool      `json:"done"`
	Success  []bool      `json:"success"`
	EpReturn []float64   `json:"episode_return"` // valid where Done
}

func NewReach(n int, seed int64) *Reach {
	r := &Reach{
		N:      n,
		Q:      make([][2]float64, n),
		Target: make([][2]float64, n),
		T:      make([]int, n),
		EpRet:  make([]float64, n),
		rng:    rand.New(rand.NewSource(seed)),
	}
	for i := 0; i < n; i++ {
		r.resetOne(i)
	}
	return r
}

// wrap maps an angle to [-pi, pi). Matches Python's ((a + pi) % 2pi) - pi.
func wrap(a float64) float64 {
	m := math.Mod(a+math.Pi, 2*math.Pi)
	if m < 0 {
		m += 2 * math.Pi
	}
	return m - math.Pi
}

// FK returns the end-effector position for joint angles q.
func FK(q [2]float64) (float64, float64) {
	x := L1*math.Cos(q[0]) + L2*math.Cos(q[0]+q[1])
	y := L1*math.Sin(q[0]) + L2*math.Sin(q[0]+q[1])
	return x, y
}

func (r *Reach) resetOne(i int) {
	r.Q[i] = [2]float64{r.rng.Float64()*2*math.Pi - math.Pi, r.rng.Float64()*2*math.Pi - math.Pi}
	rad := 0.2 + 0.7*r.rng.Float64()
	ang := r.rng.Float64()*2*math.Pi - math.Pi
	r.Target[i] = [2]float64{rad * math.Cos(ang), rad * math.Sin(ang)}
	r.T[i] = 0
	r.EpRet[i] = 0
}

// SetState overwrites the state of every instance. Used for parity tests.
func (r *Reach) SetState(q, target [][2]float64) error {
	if len(q) != r.N || len(target) != r.N {
		return errors.New("state length must equal N")
	}
	for i := 0; i < r.N; i++ {
		r.Q[i], r.Target[i], r.T[i], r.EpRet[i] = q[i], target[i], 0, 0
	}
	return nil
}

func (r *Reach) obsOne(i int) []float64 {
	q := r.Q[i]
	x, y := FK(q)
	return []float64{
		math.Cos(q[0]), math.Sin(q[0]), math.Cos(q[1]), math.Sin(q[1]),
		r.Target[i][0], r.Target[i][1], x, y,
		float64(r.T[i]) / Horizon,
	}
}

func (r *Reach) Obs() [][]float64 {
	out := make([][]float64, r.N)
	for i := range out {
		out[i] = r.obsOne(i)
	}
	return out
}

func clip(v, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, v)) }

// Step advances every instance by one action.
func (r *Reach) Step(actions [][]float64) (*StepResult, error) {
	if len(actions) != r.N {
		return nil, errors.New("need one action per env")
	}
	res := &StepResult{
		Obs: make([][]float64, r.N), Reward: make([]float64, r.N),
		Done: make([]bool, r.N), Success: make([]bool, r.N), EpReturn: make([]float64, r.N),
	}
	for i, a := range actions {
		if len(a) != ActDim {
			return nil, errors.New("action dim must be 2")
		}
		a0, a1 := clip(a[0], -1, 1), clip(a[1], -1, 1)
		r.Q[i][0] = wrap(r.Q[i][0] + a0*MaxDQ)
		r.Q[i][1] = wrap(r.Q[i][1] + a1*MaxDQ)
		r.T[i]++
		x, y := FK(r.Q[i])
		d := math.Hypot(x-r.Target[i][0], y-r.Target[i][1])
		rew := -d - ActCost*(a0*a0+a1*a1)
		succ := d < SuccessR
		if succ {
			rew += SuccessRw
		}
		r.EpRet[i] += rew
		res.Reward[i] = rew
		res.Success[i] = succ
		res.Done[i] = succ || r.T[i] >= Horizon
		if res.Done[i] {
			res.EpReturn[i] = r.EpRet[i]
			r.resetOne(i)
		}
		res.Obs[i] = r.obsOne(i)
	}
	return res, nil
}

// IKTeacher returns the expert action for an observation: drive the joints
// toward the analytic inverse-kinematics solution nearest the current pose.
func IKTeacher(obs []float64) []float64 {
	q1 := math.Atan2(obs[1], obs[0])
	q2 := math.Atan2(obs[3], obs[2])
	tx, ty := obs[4], obs[5]
	c2 := clip((tx*tx+ty*ty-L1*L1-L2*L2)/(2*L1*L2), -1, 1)
	best := [2]float64{}
	bestCost := math.Inf(1)
	for _, s := range []float64{1, -1} {
		d2 := s * math.Acos(c2)
		d1 := math.Atan2(ty, tx) - math.Atan2(L2*math.Sin(d2), L1+L2*math.Cos(d2))
		e1, e2 := wrap(d1-q1), wrap(d2-q2)
		cost := math.Abs(e1) + math.Abs(e2)
		if cost < bestCost {
			bestCost, best = cost, [2]float64{e1, e2}
		}
	}
	return []float64{clip(best[0]/MaxDQ, -1, 1), clip(best[1]/MaxDQ, -1, 1)}
}
