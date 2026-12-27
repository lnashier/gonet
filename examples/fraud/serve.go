package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"time"

	"github.com/lnashier/gonet"
)

// serve answers requests with a trained network until ctx is done.
func serve(ctx context.Context, listener net.Listener, model string) error {
	nn, err := gonet.LoadFile(model)
	if err != nil {
		return err
	}
	// Find out now, and not at the first request, if this is another network.
	if output, err := nn.Predict(make([]float64, inputs)); err != nil {
		return fmt.Errorf("%s does not fit this example: %w", model, err)
	} else if len(output) != 1 {
		return fmt.Errorf("%s does not fit this example: it has %d outputs, want 1", model, len(output))
	}

	server := &http.Server{
		Handler:           handler(nn),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      10 * time.Second,
	}
	stopped := make(chan error, 1)
	go func() {
		<-ctx.Done()
		// Let running requests finish.
		timeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		stopped <- server.Shutdown(timeout)
	}()

	log.Printf("Serving %s on http://%s", model, listener.Addr())
	if err := server.Serve(listener); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return <-stopped
}

// handler answers POST /score. The server calls it from many goroutines at
// once, which is fine because Predict does not change the network.
func handler(nn *gonet.Network) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /score", func(w http.ResponseWriter, r *http.Request) {
		t, err := readTransaction(http.MaxBytesReader(w, r.Body, 64<<10))
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		output, err := nn.Predict(t.input())
		if errors.Is(err, gonet.ErrValue) || errors.Is(err, gonet.ErrShape) {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if err != nil {
			log.Print(err)
			http.Error(w, "internal error", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]float64{"fraud_probability": output[0]})
	})
	return mux
}

// readTransaction reads {"amount": 9.99, "v": [28 numbers]}.
func readTransaction(r io.Reader) (transaction, error) {
	// Pointers tell a missing or null number from 0.
	var request struct {
		Amount *float64   `json:"amount"`
		V      []*float64 `json:"v"`
	}
	decoder := json.NewDecoder(r)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&request); err != nil {
		return transaction{}, fmt.Errorf("invalid JSON: %w", err)
	}
	if decoder.Decode(&struct{}{}) != io.EOF {
		return transaction{}, errors.New("invalid JSON: more than one value")
	}
	if request.Amount == nil || *request.Amount < 0 {
		return transaction{}, errors.New("amount is required and must not be negative")
	}
	if len(request.V) != anonymized {
		return transaction{}, fmt.Errorf("v has %d numbers, want %d", len(request.V), anonymized)
	}
	t := transaction{amount: *request.Amount}
	for i, v := range request.V {
		if v == nil {
			return transaction{}, fmt.Errorf("v[%d] is null", i)
		}
		t.v[i] = *v
	}
	return t, nil
}
