# How an agent researches your mean reversion ideas

The agent doesn't start by hunting for profit. It **learns your repo, checks the backtester, turns your ideas into precise specs, then runs a controlled loop**.

$$\text{Read repo} \to \text{Audit} \to \text{Specify} \to \text{Screen} \to \text{Backtest} \to \text{Validate} \to \text{Log and repeat}$$

## Step 0: The starting point

An illustrative repo - can be subject to change

```text
repo/
├── data/          # loaders, cleaning, universe
├── backtest/      # engine, costs, metrics
├── strategies/    # empty: the agent writes here
├── research/      # specs, trial ledger, reports
├── tests/
└── AGENTS.md      # rules the agent must follow
```

You supply the ideas and the rules in `/research/STRATEGIES.md`:

- Don't edit `backtest/` or the tests without approval.
- Don't open the holdout period.
- Log every run, including failures.
- Stop after a fixed number of trials.

These should be enforced by file permissions and code where possible, since a written rule alone can be ignored.

## Step 1: Read and audit the repo

The agent first answers: what data exists, what function a strategy must implement, when orders fill, and which costs are modelled. Then it tests the engine:

| Test | Expected result |
|---|---|
| Zero position | Zero P&L |
| Random signals | Average gross P&L near 0, net P&L negative after costs |
| Change future prices | Past signals stay unchanged |
| Higher costs, same trades | Net P&L falls |
| Synthetic mean reverting series | Strategy detects and profits before costs |
| Synthetic random walks | Passes about as often as the test's error rate |

If any test fails, research stops.

## Step 2: Turn ideas into specs !!!

"Try cointegration" is too vague. The agent writes something like this, and you approve it:

```yaml
idea: cointegration_pairs
reason: "assets share a common driver; temporary flows push them apart"
universe: point_in_time_top_50
formation_intervals: 5m
formation_window: 30days
entry_z: [1.5, 2.0, 2.5]
exit_z: x <= 0.5
stop_loss: volatility targeting
reject_if: "net out-of-sample result <= 0 at 2x costs"
```

## Step 3: Build the three spreads

**Notation:** $P_{i,t}$ is the price of asset $i$ at time $t$. $S_t$ is the spread. $t = 0, 1, \dots, T$ indexes the formation window.

### 3A. Distance method

**Step 1: put prices on one scale.**

$$\tilde P_{i,t} = \frac{P_{i,t}}{P_{i,0}} \quad\Rightarrow\quad \tilde P_{i,0} = 1$$

**Step 2: measure how far apart assets $i$ and $j$ travel,** using the sum of squared differences $D_{ij}$.

$$D_{ij} = \sum_{t=0}^{T} \left(\tilde P_{i,t} - \tilde P_{j,t}\right)^2$$

**Step 3:** pick the pairs with the smallest $D_{ij}$ and set $S_t = \tilde P_{i,t} - \tilde P_{j,t}$.

**Assumption:** assets that moved together will keep doing so. A small distance is **not** a statistical test of mean reversion.

### 3B. Cointegration (Engle–Granger, two assets)

Let $y_t = \ln P_{A,t}$ and $x_t = \ln P_{B,t}$.

**Assumption:** each is $I(1)$, meaning non-stationary in levels but stationary after one difference.

**Step 1: propose a linear relation** with intercept $a$, hedge ratio $b$ and residual $u_t$.

$$y_t = a + b x_t + u_t$$

**Step 2: least squares** chooses $a, b$ to minimise

$$Q(a,b) = \sum_t (y_t - a - b x_t)^2$$

**Step 3:** set $\partial Q/\partial a = 0$ (chain rule). $\bar x, \bar y$ are sample means.

$$-2\sum_t (y_t - a - bx_t) = 0 \;\Rightarrow\; \hat a = \bar y - \hat b \bar x$$

**Step 4:** set $\partial Q/\partial b = 0$.

$$-2\sum_t x_t (y_t - a - bx_t) = 0$$

**Step 5:** substitute $\hat a$.

$$\sum_t x_t \left[(y_t - \bar y) - \hat b (x_t - \bar x)\right] = 0$$

**Step 6:** because $\sum_t \left[(y_t-\bar y) - \hat b(x_t - \bar x)\right] = 0$, we may replace $x_t$ with $x_t - \bar x$. Solving gives

$$\hat b = \frac{\sum_t (x_t-\bar x)(y_t-\bar y)}{\sum_t (x_t-\bar x)^2}$$

**Step 7:** the spread is the residual.

$$S_t = y_t - \hat a - \hat b x_t$$

**Step 8: test the spread** with an Augmented Dickey–Fuller regression. $\Delta S_t = S_t - S_{t-1}$, $c$ is a constant, $\phi$ measures the pull from the last level, $\psi_k$ are lag coefficients, $p$ is the lag count and $\varepsilon_t$ is noise.

$$\Delta S_t = c + \phi S_{t-1} + \sum_{k=1}^{p} \psi_k \Delta S_{t-k} + \varepsilon_t$$

$$H_0: \phi = 0 \text{ (no cointegration)} \qquad H_1: \phi < 0$$

Since $\hat b$ was estimated, ordinary ADF critical values are wrong here. Use Engle–Granger values (`statsmodels.tsa.stattools.coint`). Swapping $A$ and $B$ can change the result, so fix the direction in the spec.

### 3C. Portfolio spread (Johansen, $n$ assets)

Let $X_t$ be the $n \times 1$ vector of log prices.

**Step 1: start with a VAR(1)**, with constant vector $\mu$, coefficient matrix $A$ and noise vector $\varepsilon_t$.

$$X_t = \mu + A X_{t-1} + \varepsilon_t$$

**Step 2:** subtract $X_{t-1}$ from both sides. $I$ is the identity matrix.

$$\Delta X_t = \mu + \Pi X_{t-1} + \varepsilon_t, \qquad \Pi = A - I$$

More lags add terms in $\Delta X_{t-k}$.

**Step 3: read the rank** $r$ of $\Pi$.

- $r = 0$: no cointegration.
- $0 < r < n$: there are $r$ stationary combinations.
- $r = n$: the levels are already stationary.

**Step 4:** for $0<r<n$, factorise $\Pi = \alpha\beta^\top$, where $\beta$ ($n \times r$) holds the portfolio weights and $\alpha$ ($n \times r$) the adjustment speeds.

**Step 5: estimate.** Regress $\Delta X_t$ and $X_{t-1}$ on the constant and lagged differences, giving residuals $R_{0t}$ and $R_{1t}$. Define the moment matrices

$$M_{ij} = \frac{1}{T}\sum_{t=1}^{T} R_{it}R_{jt}^\top, \qquad i,j \in \{0,1\}$$

**Step 6:** maximising the Gaussian likelihood under rank $r$ reduces to this generalised eigenvalue problem (stated, not derived here):

$$\det\left(\lambda M_{11} - M_{10}M_{00}^{-1}M_{01}\right) = 0$$

Here $\lambda_1 > \lambda_2 > \dots > \lambda_n$ are the eigenvalues.

**Step 7: choose** $r$ with the trace statistic for $H_0$: rank $\le r$.

$$LR(r) = -T\sum_{i=r+1}^{n}\ln(1-\lambda_i)$$

**Step 8:** with $v_1$ the eigenvector of $\lambda_1$ and $r \ge 1$, set $S_t = v_1^\top X_t$.

## Step 4: One shared test of mean reversion speed

All three methods now give a series $S_t$. **Model assumption:** it follows an Ornstein–Uhlenbeck process, where $\kappa>0$ is reversion speed, $\theta$ the long-run mean, $\sigma$ volatility and $W_t$ Brownian motion.

$$dS_t = \kappa(\theta - S_t)\,dt + \sigma\, dW_t$$

**Step 1:** apply the product rule to $e^{\kappa t}S_t$. There is no cross-variation term because $e^{\kappa t}$ is deterministic and smooth.

$$d\left(e^{\kappa t}S_t\right) = \kappa e^{\kappa t}S_t\,dt + e^{\kappa t}\,dS_t$$

**Step 2:** substitute $dS_t$. The $S_t$ terms cancel.

$$d\left(e^{\kappa t}S_t\right) = \kappa\theta e^{\kappa t}\,dt + \sigma e^{\kappa t}\,dW_t$$

**Step 3:** integrate from $t$ to $t+\Delta$, where $\Delta$ is the time step, then multiply by $e^{-\kappa(t+\Delta)}$.

$$S_{t+\Delta} = e^{-\kappa\Delta}S_t + \theta\left(1-e^{-\kappa\Delta}\right) + \eta_{t+\Delta}$$

$$\eta_{t+\Delta} = \sigma\int_t^{t+\Delta} e^{-\kappa(t+\Delta-s)}\,dW_s$$

**Step 4:** find the noise variance $v$ using Itô isometry.

$$v = \sigma^2\int_t^{t+\Delta} e^{-2\kappa(t+\Delta-s)}\,ds = \frac{\sigma^2}{2\kappa}\left(1-e^{-2\kappa\Delta}\right)$$

**Step 5:** this is an AR(1) regression, $S_{t+\Delta} = g + h S_t + \eta_{t+\Delta}$. Match coefficients, requiring $0<h<1$.

$$\kappa = -\frac{\ln h}{\Delta}, \qquad \theta = \frac{g}{1-h}, \qquad \sigma^2 = \frac{2\kappa v}{1-h^2}$$

**Step 6: half-life** $\tau$. Since $E[\eta]=0$, $E[S_t-\theta] = (S_0-\theta)e^{-\kappa t}$. Set $e^{-\kappa\tau} = \tfrac12$ and take logs.

$$\tau = \frac{\ln 2}{\kappa}$$

**Step 7: signal.** The stationary standard deviation is the limit of $\sqrt{v}$ as $\Delta\to\infty$.

$$z_t = \frac{S_t - \theta}{\sigma/\sqrt{2\kappa}}$$

Short the spread if $z_t > 2$, long if $z_t < -2$, exit near $|z_t| < 0.5$. Estimate all parameters on the formation window only. A signal at $t$ earns P&L from the next fill onward.

## Step 5: The agent's research loop

**Why a funnel matters:** 50 assets give

$$\binom{50}{2} = \frac{50 \times 49}{2} = 1225 \text{ pairs}$$

If none were truly cointegrated, a 5% test would still pass about $1225 \times 0.05 \approx 61$.

The order of work:

1. **Filter** by liquidity and economic grouping.
2. **Form** spreads on the training window.
3. **Screen** by test result and a half-life that fits the holding period.
4. **Backtest** the next unseen window with costs, funding or borrow.
5. **Roll** both windows forward and repeat (walk-forward).
6. **Diagnose** failures.
7. **Propose** one change with a reason, log it, and rerun.
8. **Validate** the few survivors, then open the holdout once.

### A hypothetical diagnosis step:

| Agent observes | Proposes next |
|---|---|
| Gross profit, net loss | Higher entry threshold or longer half-life pairs |
| Hedge ratio drifts | Rolling regression or Kalman filter. Prefer Simpler Indicators |
| Losses cluster in trends | A pre-defined regime filter |
| Position sizing and stop loss  | Volatility targeting and stop loss measures| 
| No gross profit | Reject the idea |

Every change adds to the trial count. Compare the three methods on the same universe, dates and costs, with distance as the simple baseline.

## What you would type

> Read the repo and AGENTS.md. Run the engine tests and report failures. Don't write strategies yet. Then draft specs for distance, Engle–Granger and Johansen pairs or baskets, list your assumptions, and wait for my approval. Budget: 60 trials.

**Your job** is to approve specs, question the economic reason and decide what survives. **The agent's job** is to code, test, record and propose.