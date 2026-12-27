package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/lnashier/gonet"
)

func network(t *testing.T, inputs int, output gonet.Layer) *gonet.Network {
	t.Helper()
	nn, err := gonet.New(gonet.Config{Inputs: inputs, Layers: []gonet.Layer{output}, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	return nn
}

var probability = gonet.Layer{Size: 1, Activation: gonet.Sigmoid}

func body(amount, first string, count int) string {
	return fmt.Sprintf(`{"amount":%s,"v":[%s%s]}`, amount, first, strings.Repeat(",0", count-1))
}

func post(h http.Handler, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/score", strings.NewReader(body)))
	return w
}

func TestScoreConcurrently(t *testing.T) {
	nn := network(t, inputs, probability)
	h := handler(nn)
	var wg sync.WaitGroup
	for i := range 50 {
		wg.Go(func() {
			tr := transaction{amount: 9.99}
			tr.v[0] = float64(i)
			want, err := nn.Predict(tr.input())
			if err != nil {
				t.Error(err)
				return
			}
			w := post(h, body("9.99", fmt.Sprint(i), anonymized))
			var got struct {
				Probability float64 `json:"fraud_probability"`
			}
			if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil || w.Code != http.StatusOK {
				t.Errorf("status %d, body %q, err %v", w.Code, w.Body, err)
				return
			}
			if got.Probability != want[0] {
				t.Errorf("got %v, want %v", got.Probability, want[0])
			}
		})
	}
	wg.Wait()
}

func TestScoreRejectsInvalidRequests(t *testing.T) {
	nn, err := gonet.New(gonet.Config{
		Inputs: inputs, Layers: []gonet.Layer{probability},
		Scaling: gonet.Scaling{Offsets: make([]float64, inputs), Scales: slicesOf(1e-10, inputs)},
	})
	if err != nil {
		t.Fatal(err)
	}
	h := handler(nn)
	good := body("1", "0", anonymized)
	if w := post(h, good); w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
	for name, content := range map[string]string{
		"empty":           "",
		"not JSON":        "hello",
		"two values":      good + good,
		"no amount":       strings.Replace(good, `"amount":1,`, "", 1),
		"negative amount": body("-1", "0", anonymized),
		"too few":         body("1", "0", 27),
		"too many":        body("1", "0", 29),
		"null":            body("1", "null", anonymized),
		"text":            body("1", `"0"`, anonymized),
		"unknown field":   strings.Replace(good, "{", `{"time":5,`, 1),
		"too large":       strings.Repeat(" ", 100<<10) + good,
		// Valid JSON, which gonet itself rejects.
		"infinite after scaling": body("1", "1e300", anonymized),
	} {
		if w := post(h, content); w.Code != http.StatusBadRequest || w.Body.Len() < 5 {
			t.Errorf("%s: status %d, body %q, want 400 and a reason", name, w.Code, w.Body)
		}
	}

	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/score", nil))
	if w.Code != http.StatusMethodNotAllowed {
		t.Errorf("GET: status %d, want 405", w.Code)
	}
}

func slicesOf(value float64, n int) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = value
	}
	return s
}

func listen(t *testing.T) net.Listener {
	t.Helper()
	l, err := net.Listen("tcp", "localhost:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	return l
}

func TestServe(t *testing.T) {
	model := filepath.Join(t.TempDir(), "model.json")
	if err := network(t, inputs, probability).SaveFile(model); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	l, done := listen(t), make(chan error, 1)
	go func() { done <- serve(ctx, l, model) }()

	response, err := http.Post("http://"+l.Addr().String()+"/score", "application/json",
		strings.NewReader(body("1", "0", anonymized)))
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Errorf("status %d, want 200", response.StatusCode)
	}
	cancel()
	if err := <-done; err != nil {
		t.Errorf("stopping: %v", err)
	}
}

func TestServeRejectsOtherModels(t *testing.T) {
	folder := t.TempDir()
	for name, nn := range map[string]*gonet.Network{
		"inputs":  network(t, 2, probability),
		"outputs": network(t, inputs, gonet.Layer{Size: 2, Activation: gonet.Softmax}),
	} {
		model := filepath.Join(folder, name)
		if err := nn.SaveFile(model); err != nil {
			t.Fatal(err)
		}
		if err := serve(t.Context(), listen(t), model); err == nil {
			t.Errorf("a model with other %s was accepted", name)
		}
	}
	if err := serve(t.Context(), listen(t), filepath.Join(folder, "missing")); err == nil {
		t.Error("a missing model was accepted")
	}
}
