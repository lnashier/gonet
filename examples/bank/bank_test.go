package main

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/lnashier/gonet"
)

const header = "age,job,marital,education,default,balance,housing,loan,contact,day_of_week,month,duration,campaign,pdays,previous,poutcome,y\n"

func TestRead(t *testing.T) {
	file := header +
		"58,management,married,tertiary,no,2143,yes,no,NaN,5,may,261,1,-1,0,NaN,no\n" +
		"33,NaN,single,NaN,no,-5,no,yes,cellular,6,jun,90,2,182,3,success,yes\n"
	customers, err := read(strings.NewReader(file), false)
	if err != nil {
		t.Fatal(err)
	}
	if len(customers) != 2 || customers[0].bought || !customers[1].bought {
		t.Fatalf("got %v", customers)
	}
	first, second := customers[0].record, customers[1].record
	if first["age"] != 58.0 || first["job"] != "management" || first["contact"] != nil || first["pdays"] != nil || first["poutcome"] != nil {
		t.Errorf("first customer: %v", first)
	}
	if second["job"] != nil || second["balance"] != -5.0 || second["pdays"] != 182.0 || second["poutcome"] != "success" {
		t.Errorf("second customer: %v", second)
	}
	for _, name := range []string{"duration", "month", "y"} {
		if _, ok := first[name]; ok {
			t.Errorf("the record has %s, which must not be used", name)
		}
	}
	if customers, err = read(strings.NewReader(file), true); err != nil || customers[0].record["duration"] != 261.0 {
		t.Errorf("with the duration: got %v, %v", customers, err)
	}

	for name, file := range map[string]string{
		"empty":          "",
		"missing column": "age,y\n58,no\n",
		"bad number":     header + "x,management,married,tertiary,no,2143,yes,no,NaN,5,may,261,1,-1,0,NaN,no\n",
		"bad result":     header + "58,management,married,tertiary,no,2143,yes,no,NaN,5,may,261,1,-1,0,NaN,maybe\n",
		"short row":      header + "58,management\n",
	} {
		if _, err := read(strings.NewReader(file), false); err == nil {
			t.Errorf("%s: got no error", name)
		}
	}
}

func TestShareInTop(t *testing.T) {
	scores, bought := []float64{0.1, 0.9, 0.5, 0.7}, []bool{true, true, false, false}
	for n, want := range map[int]float64{1: 1, 2: 0.5, 4: 0.5} {
		if got := shareInTop(scores, bought, n); got != want {
			t.Errorf("top %d: got %v, want %v", n, got, want)
		}
	}
}

// madeUp returns customers of whom mostly students and earlier buyers buy.
func madeUp(t *testing.T) []customer {
	rng := rand.New(rand.NewPCG(1, 0))
	var file strings.Builder
	file.WriteString(header)
	for range 2000 {
		job, days, before, outcome, y := "technician", "-1", 0, "NaN", "no"
		if rng.IntN(5) == 0 {
			job = "student"
		}
		if rng.IntN(5) == 0 {
			days, before, outcome = "90", 1, "success"
		}
		if (job == "student" || outcome == "success") != (rng.IntN(20) == 0) {
			y = "yes"
		}
		fmt.Fprintf(&file, "%d,%s,single,tertiary,no,%d,yes,no,cellular,5,may,100,1,%s,%d,%s,%s\n",
			20+rng.IntN(50), job, rng.IntN(3000), days, before, outcome, y)
	}
	customers, err := read(strings.NewReader(file.String()), false)
	if err != nil {
		t.Fatal(err)
	}
	return customers
}

func TestTrainAndTest(t *testing.T) {
	folder := t.TempDir()
	for _, random := range []bool{false, true} {
		o := options{seeds: 2, random: random}
		data, err := split(madeUp(t), random)
		if err != nil {
			t.Fatal(err)
		}
		if len(data.training) != 1200 || len(data.validation) != 400 || len(data.test) != 400 {
			t.Fatalf("got %d, %d and %d customers", len(data.training), len(data.validation), len(data.test))
		}
		if err := train(t.Context(), data, folder, o); err != nil {
			t.Fatal(err)
		}
		if err := test(data, folder, o); err != nil {
			t.Fatal(err)
		}
		if err := export(data, folder, o); err != nil {
			t.Fatal(err)
		}
		nn, err := gonet.LoadFile(o.modelName(folder, 0))
		if err != nil {
			t.Fatal(err)
		}
		if r, err := measure(nn, data.test); err != nil || r.inHundred < 85 || r.area < 0.85 {
			t.Errorf("random %v: got %v, %v", random, r, err)
		}
	}
	model := options{}.modelName(folder, 0)
	if err := printScore(model, `{"job": "student", "age": 24}`); err != nil {
		t.Error(err)
	}
	if err := printScore(model, `{"jobb": "student"}`); !errors.Is(err, gonet.ErrShape) {
		t.Errorf("unknown column: got %v, want ErrShape", err)
	}
}

func TestCommands(t *testing.T) {
	for _, args := range [][]string{nil, {"sell"}, {"train", "-seeds", "0"}, {"score"}, {"train", "-unknown"}} {
		if err := run(t.Context(), args); err == nil {
			t.Errorf("%q: got no error", args)
		}
	}
}
