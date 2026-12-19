package server

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"net/http"
	"time"

	"github.com/alisoncossette/loopwright/envd/internal/sim"
)

// Binary wire format (all little-endian, no header; sizes follow from N):
//
//	step.bin    request:  actions  N*ActDim float64
//	            response: obs      N*ObsDim float64
//	                      reward   N float64
//	                      ep_ret   N float64
//	                      done     N uint8
//	                      success  N uint8
//	teacher.bin request:  obs      B*ObsDim float64
//	            response: actions  B*ActDim float64
//
// Compared with JSON this skips float formatting/parsing, which dominates
// the cost of a remote step (see docs/benchmarks.md).

func readFloats(r io.Reader, want int) ([]float64, error) {
	buf, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	if want >= 0 && len(buf) != 8*want {
		return nil, fmt.Errorf("body is %d bytes, want %d", len(buf), 8*want)
	}
	if len(buf)%8 != 0 {
		return nil, fmt.Errorf("body length %d is not a multiple of 8", len(buf))
	}
	out := make([]float64, len(buf)/8)
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(buf[8*i:]))
	}
	return out, nil
}

func putFloat(buf []byte, off int, v float64) int {
	binary.LittleEndian.PutUint64(buf[off:], math.Float64bits(v))
	return off + 8
}

func (s *Server) stepBinary(w http.ResponseWriter, r *http.Request) {
	b := s.get(r.PathValue("id"))
	if b == nil {
		s.fail(w, http.StatusNotFound, "unknown env batch")
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	n := b.env.N
	flat, err := readFloats(r.Body, n*sim.ActDim)
	if err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	acts := make([][]float64, n)
	for i := range acts {
		acts[i] = flat[i*sim.ActDim : (i+1)*sim.ActDim]
	}
	t0 := time.Now()
	res, err := b.env.Step(acts)
	el := time.Since(t0)
	if err != nil {
		s.fail(w, http.StatusBadRequest, err.Error())
		return
	}
	out := make([]byte, 8*n*(sim.ObsDim+2)+2*n)
	off := 0
	for _, o := range res.Obs {
		for _, v := range o {
			off = putFloat(out, off, v)
		}
	}
	for _, v := range res.Reward {
		off = putFloat(out, off, v)
	}
	for _, v := range res.EpReturn {
		off = putFloat(out, off, v)
	}
	for i := 0; i < n; i++ {
		if res.Done[i] {
			out[off+i] = 1
		}
		if res.Success[i] {
			out[off+n+i] = 1
		}
	}
	s.envSteps.Add(uint64(n))
	s.stepCalls.Add(1)
	s.stepNanos.Add(uint64(el.Nanoseconds()))
	w.Header().Set("Content-Type", "application/octet-stream")
	_, _ = w.Write(out)
}

func (s *Server) teacherBinary(w http.ResponseWriter, r *http.Request) {
	flat, err := readFloats(r.Body, -1)
	if err != nil || len(flat)%sim.ObsDim != 0 {
		s.fail(w, http.StatusBadRequest, fmt.Sprintf("body must be B*%d float64", sim.ObsDim))
		return
	}
	bsz := len(flat) / sim.ObsDim
	out := make([]byte, 8*bsz*sim.ActDim)
	off := 0
	for i := 0; i < bsz; i++ {
		for _, v := range sim.IKTeacher(flat[i*sim.ObsDim : (i+1)*sim.ObsDim]) {
			off = putFloat(out, off, v)
		}
	}
	s.teacherCalls.Add(1)
	s.teacherObs.Add(uint64(bsz))
	w.Header().Set("Content-Type", "application/octet-stream")
	_, _ = w.Write(out)
}
