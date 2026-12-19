// Package server exposes vectorized environments and a teacher policy over
// HTTP/JSON so that rollout workers can run on different machines from the
// simulators (and from the teacher model).
package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/alisoncossette/loopwright/envd/internal/sim"
)

const (
	maxEnvsPerBatch = 65536
	maxBatches      = 1024
	maxBodyBytes    = 64 << 20
)

type batch struct {
	mu  sync.Mutex
	env *sim.Reach
}

// Server owns all environment batches. It is safe for concurrent use:
// different batches step in parallel, a single batch steps serially.
type Server struct {
	mu      sync.RWMutex
	batches map[string]*batch
	nextID  atomic.Uint64

	// metrics
	reqTotal     atomic.Uint64
	reqErrors    atomic.Uint64
	envSteps     atomic.Uint64
	stepNanos    atomic.Uint64
	stepCalls    atomic.Uint64
	teacherCalls atomic.Uint64
	teacherObs   atomic.Uint64
	started      time.Time
}

func New() *Server {
	return &Server{batches: map[string]*batch{}, started: time.Now()}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	})
	mux.HandleFunc("GET /metrics", s.metrics)
	mux.HandleFunc("POST /v1/envs", s.create)
	mux.HandleFunc("POST /v1/envs/{id}/reset", s.reset)
	mux.HandleFunc("POST /v1/envs/{id}/step", s.step)
	mux.HandleFunc("DELETE /v1/envs/{id}", s.del)
	mux.HandleFunc("POST /v1/teacher", s.teacher)
	mux.HandleFunc("POST /v1/envs/{id}/step.bin", s.stepBinary)
	mux.HandleFunc("POST /v1/teacher.bin", s.teacherBinary)
	return s.count(mux)
}

func (s *Server) count(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.reqTotal.Add(1)
		r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) fail(w http.ResponseWriter, code int, msg string) {
	s.reqErrors.Add(1)
	writeJSON(w, code, map[string]string{"error": msg})
}

func decode(r *http.Request, v any) error {
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	return dec.Decode(v)
}

func (s *Server) get(id string) *batch {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.batches[id]
}

type createReq struct {
	N    int   `json:"n"`
	Seed int64 `json:"seed"`
}

func (s *Server) create(w http.ResponseWriter, r *http.Request) {
	var req createReq
	if err := decode(r, &req); err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.N < 1 || req.N > maxEnvsPerBatch {
		s.fail(w, http.StatusBadRequest, fmt.Sprintf("n must be in [1, %d]", maxEnvsPerBatch))
		return
	}
	s.mu.Lock()
	if len(s.batches) >= maxBatches {
		s.mu.Unlock()
		s.fail(w, http.StatusTooManyRequests, "too many env batches")
		return
	}
	id := strconv.FormatUint(s.nextID.Add(1), 10)
	b := &batch{env: sim.NewReach(req.N, req.Seed)}
	s.batches[id] = b
	s.mu.Unlock()
	writeJSON(w, http.StatusCreated, map[string]any{
		"id": id, "obs_dim": sim.ObsDim, "act_dim": sim.ActDim, "horizon": sim.Horizon, "obs": b.env.Obs(),
	})
}

type resetReq struct {
	Seed   *int64       `json:"seed"`
	Q      [][2]float64 `json:"q"`
	Target [][2]float64 `json:"target"`
}

func (s *Server) reset(w http.ResponseWriter, r *http.Request) {
	b := s.get(r.PathValue("id"))
	if b == nil {
		s.fail(w, http.StatusNotFound, "unknown env batch")
		return
	}
	var req resetReq
	if err := decode(r, &req); err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if req.Seed != nil {
		b.env = sim.NewReach(b.env.N, *req.Seed)
	}
	if req.Q != nil || req.Target != nil {
		if err := b.env.SetState(req.Q, req.Target); err != nil {
			s.fail(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"obs": b.env.Obs()})
}

type stepReq struct {
	Actions [][]float64 `json:"actions"`
}

func (s *Server) step(w http.ResponseWriter, r *http.Request) {
	b := s.get(r.PathValue("id"))
	if b == nil {
		s.fail(w, http.StatusNotFound, "unknown env batch")
		return
	}
	var req stepReq
	if err := decode(r, &req); err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	b.mu.Lock()
	t0 := time.Now()
	res, err := b.env.Step(req.Actions)
	el := time.Since(t0)
	n := b.env.N
	b.mu.Unlock()
	if err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	s.envSteps.Add(uint64(n))
	s.stepCalls.Add(1)
	s.stepNanos.Add(uint64(el.Nanoseconds()))
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) del(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	s.mu.Lock()
	_, ok := s.batches[id]
	delete(s.batches, id)
	s.mu.Unlock()
	if !ok {
		s.fail(w, http.StatusNotFound, "unknown env batch")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

type teacherReq struct {
	Obs [][]float64 `json:"obs"`
}

func (s *Server) teacher(w http.ResponseWriter, r *http.Request) {
	var req teacherReq
	if err := decode(r, &req); err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	out := make([][]float64, len(req.Obs))
	for i, o := range req.Obs {
		if len(o) != sim.ObsDim {
			s.fail(w, http.StatusBadRequest, fmt.Sprintf("obs %d has dim %d, want %d", i, len(o), sim.ObsDim))
			return
		}
		out[i] = sim.IKTeacher(o)
	}
	s.teacherCalls.Add(1)
	s.teacherObs.Add(uint64(len(req.Obs)))
	writeJSON(w, http.StatusOK, map[string]any{"actions": out})
}

func (s *Server) metrics(w http.ResponseWriter, _ *http.Request) {
	s.mu.RLock()
	nb := len(s.batches)
	s.mu.RUnlock()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	fmt.Fprintf(w, "# TYPE envd_requests_total counter\nenvd_requests_total %d\n", s.reqTotal.Load())
	fmt.Fprintf(w, "# TYPE envd_request_errors_total counter\nenvd_request_errors_total %d\n", s.reqErrors.Load())
	fmt.Fprintf(w, "# TYPE envd_env_steps_total counter\nenvd_env_steps_total %d\n", s.envSteps.Load())
	fmt.Fprintf(w, "# TYPE envd_step_seconds_sum counter\nenvd_step_seconds_sum %g\n", float64(s.stepNanos.Load())/1e9)
	fmt.Fprintf(w, "# TYPE envd_step_calls_total counter\nenvd_step_calls_total %d\n", s.stepCalls.Load())
	fmt.Fprintf(w, "# TYPE envd_teacher_obs_total counter\nenvd_teacher_obs_total %d\n", s.teacherObs.Load())
	fmt.Fprintf(w, "# TYPE envd_batches gauge\nenvd_batches %d\n", nb)
	fmt.Fprintf(w, "# TYPE envd_uptime_seconds gauge\nenvd_uptime_seconds %g\n", time.Since(s.started).Seconds())
}
