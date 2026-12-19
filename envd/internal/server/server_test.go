package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func do(t *testing.T, h http.Handler, method, path string, body any) (int, map[string]any) {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		_ = json.NewEncoder(&buf).Encode(body)
	}
	req := httptest.NewRequest(method, path, &buf)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	out := map[string]any{}
	_ = json.Unmarshal(rec.Body.Bytes(), &out)
	return rec.Code, out
}

func TestLifecycle(t *testing.T) {
	h := New().Handler()
	code, out := do(t, h, "POST", "/v1/envs", map[string]any{"n": 3, "seed": 1})
	if code != http.StatusCreated {
		t.Fatalf("create: %d %v", code, out)
	}
	id := out["id"].(string)
	if len(out["obs"].([]any)) != 3 {
		t.Fatal("expected 3 observations")
	}
	acts := [][]float64{{1, 0}, {0, 1}, {-1, -1}}
	code, out = do(t, h, "POST", "/v1/envs/"+id+"/step", map[string]any{"actions": acts})
	if code != http.StatusOK || len(out["reward"].([]any)) != 3 {
		t.Fatalf("step: %d %v", code, out)
	}
	if code, _ = do(t, h, "DELETE", "/v1/envs/"+id, nil); code != http.StatusNoContent {
		t.Fatalf("delete: %d", code)
	}
	if code, _ = do(t, h, "POST", "/v1/envs/"+id+"/step", map[string]any{"actions": acts}); code != http.StatusNotFound {
		t.Fatalf("step after delete: %d", code)
	}
}

func TestValidation(t *testing.T) {
	h := New().Handler()
	if code, _ := do(t, h, "POST", "/v1/envs", map[string]any{"n": 0}); code != http.StatusBadRequest {
		t.Fatalf("n=0 accepted: %d", code)
	}
	if code, _ := do(t, h, "POST", "/v1/envs", map[string]any{"n": 1, "bogus": 1}); code != http.StatusBadRequest {
		t.Fatalf("unknown field accepted: %d", code)
	}
	_, out := do(t, h, "POST", "/v1/envs", map[string]any{"n": 2})
	id := out["id"].(string)
	if code, _ := do(t, h, "POST", "/v1/envs/"+id+"/step", map[string]any{"actions": [][]float64{{0, 0}}}); code != http.StatusBadRequest {
		t.Fatalf("wrong action count accepted: %d", code)
	}
	if code, _ := do(t, h, "POST", "/v1/teacher", map[string]any{"obs": [][]float64{{1, 2}}}); code != http.StatusBadRequest {
		t.Fatalf("bad obs dim accepted: %d", code)
	}
}

func TestConcurrentBatches(t *testing.T) {
	h := New().Handler()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, out := do(t, h, "POST", "/v1/envs", map[string]any{"n": 16})
			id := out["id"].(string)
			acts := make([][]float64, 16)
			for i := range acts {
				acts[i] = []float64{0.2, 0.2}
			}
			for s := 0; s < 100; s++ {
				if code, _ := do(t, h, "POST", "/v1/envs/"+id+"/step", map[string]any{"actions": acts}); code != 200 {
					t.Errorf("step failed: %d", code)
					return
				}
			}
		}()
	}
	wg.Wait()
	req := httptest.NewRequest("GET", "/metrics", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if !strings.Contains(rec.Body.String(), "envd_env_steps_total 12800") {
		t.Fatalf("unexpected metrics:\n%s", rec.Body.String())
	}
}

func TestBinaryStepMatchesJSON(t *testing.T) {
	h := New().Handler()
	_, a := do(t, h, "POST", "/v1/envs", map[string]any{"n": 5, "seed": 9})
	_, b := do(t, h, "POST", "/v1/envs", map[string]any{"n": 5, "seed": 9})
	acts := [][]float64{{1, 0}, {0, 1}, {-1, -1}, {0.3, 0.2}, {2, -2}}
	var raw bytes.Buffer
	for _, a := range acts {
		for _, v := range a {
			_ = binary.Write(&raw, binary.LittleEndian, v)
		}
	}
	for step := 0; step < 60; step++ {
		_, js := do(t, h, "POST", "/v1/envs/"+a["id"].(string)+"/step", map[string]any{"actions": acts})
		req := httptest.NewRequest("POST", "/v1/envs/"+b["id"].(string)+"/step.bin", bytes.NewReader(raw.Bytes()))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != 200 {
			t.Fatalf("binary step: %d %s", rec.Code, rec.Body.String())
		}
		body := rec.Body.Bytes()
		if len(body) != 8*5*11+10 {
			t.Fatalf("binary body length %d", len(body))
		}
		rewards := js["reward"].([]any)
		for i := 0; i < 5; i++ {
			got := math.Float64frombits(binary.LittleEndian.Uint64(body[8*(5*9+i):]))
			if got != rewards[i].(float64) {
				t.Fatalf("step %d env %d reward %v vs json %v", step, i, got, rewards[i])
			}
			done := body[8*5*11+i] == 1
			if done != js["done"].([]any)[i].(bool) {
				t.Fatalf("step %d env %d done mismatch", step, i)
			}
		}
	}
	req := httptest.NewRequest("POST", "/v1/envs/"+b["id"].(string)+"/step.bin", bytes.NewReader([]byte{1, 2, 3}))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("short body accepted: %d", rec.Code)
	}
}
