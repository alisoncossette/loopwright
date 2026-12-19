package sim

import (
	"math"
	"testing"
)

func TestWrap(t *testing.T) {
	for _, c := range []struct{ in, want float64 }{
		{0, 0}, {math.Pi, -math.Pi}, {-math.Pi, -math.Pi}, {3 * math.Pi / 2, -math.Pi / 2}, {-7, -7 + 2*math.Pi},
	} {
		if got := wrap(c.in); math.Abs(got-c.want) > 1e-12 {
			t.Errorf("wrap(%v)=%v want %v", c.in, got, c.want)
		}
	}
}

func TestDeterministicSeed(t *testing.T) {
	a, b := NewReach(8, 42), NewReach(8, 42)
	acts := make([][]float64, 8)
	for i := range acts {
		acts[i] = []float64{0.3, -0.7}
	}
	for s := 0; s < 120; s++ {
		ra, _ := a.Step(acts)
		rb, _ := b.Step(acts)
		for i := range ra.Reward {
			if ra.Reward[i] != rb.Reward[i] || ra.Done[i] != rb.Done[i] {
				t.Fatalf("divergence at step %d env %d", s, i)
			}
		}
	}
}

func TestHorizonAutoReset(t *testing.T) {
	r := NewReach(4, 1)
	zero := [][]float64{{0, 0}, {0, 0}, {0, 0}, {0, 0}}
	var res *StepResult
	for s := 0; s < Horizon; s++ {
		res, _ = r.Step(zero)
	}
	for i := 0; i < 4; i++ {
		if !res.Done[i] {
			t.Fatalf("env %d not done at horizon", i)
		}
		if r.T[i] != 0 || res.Obs[i][8] != 0 {
			t.Fatalf("env %d not auto-reset", i)
		}
	}
}

func TestIKTeacherSolvesTask(t *testing.T) {
	r := NewReach(256, 7)
	succ, eps := 0, 0
	for s := 0; s < Horizon*4; s++ {
		obs := r.Obs()
		acts := make([][]float64, r.N)
		for i := range obs {
			acts[i] = IKTeacher(obs[i])
		}
		res, err := r.Step(acts)
		if err != nil {
			t.Fatal(err)
		}
		for i := range res.Done {
			if res.Done[i] {
				eps++
				if res.Success[i] {
					succ++
				}
			}
		}
	}
	if rate := float64(succ) / float64(eps); rate < 0.95 {
		t.Fatalf("teacher success rate %.3f < 0.95", rate)
	}
}

func BenchmarkStep1024(b *testing.B) {
	r := NewReach(1024, 0)
	acts := make([][]float64, r.N)
	for i := range acts {
		acts[i] = []float64{0.5, -0.5}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r.Step(acts)
	}
}
