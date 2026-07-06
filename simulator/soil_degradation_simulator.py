"""
Soil Degradation Prediction Simulator — LMU Journal
Remote sensing + ML + HMM + Multi-objective Optimization
Fernando May Fuentes (LJ2502204) — IPN UPIITA / Beihang
"""
import numpy as np, json, os, time, warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── Constants ─────────────────────────────────────────────────────────────
DEG_STATES = ['none', 'slight', 'moderate', 'severe']
N_DEG = len(DEG_STATES)
N_FEATURES = 6  # NDVI, EVI, SM, LST, slope, prec

# ── Data Generator ────────────────────────────────────────────────────────

def generate_region_pixels(n_pixels=3000, n_timesteps=60, seed=42):
    """Generate synthetic multi-temporal remote sensing data with degradation."""
    rng = np.random.default_rng(seed)
    pixels = []
    labels = []

    # HMM transition matrix for degradation (slow progression)
    P_hmm = np.array([[0.85, 0.12, 0.03, 0.00],
                      [0.00, 0.82, 0.15, 0.03],
                      [0.00, 0.00, 0.80, 0.20],
                      [0.00, 0.00, 0.00, 1.00]])

    for p in range(n_pixels):
        deg_state = 0
        X = np.zeros((n_timesteps, N_FEATURES))
        y = np.zeros(n_timesteps, dtype=int)

        base_ndvi = rng.uniform(0.5, 0.8)
        base_evi = rng.uniform(0.3, 0.6)
        base_sm = rng.uniform(0.2, 0.4)
        base_lst = rng.uniform(295, 310)
        slope = rng.uniform(0, 20)
        prec = rng.uniform(400, 1200)

        for t in range(n_timesteps):
            deg_state = rng.choice(N_DEG, p=P_hmm[deg_state])
            y[t] = deg_state

            degrade_factor = deg_state / 3.0
            season = np.sin(2 * np.pi * t / 12) * 0.1

            ndvi = base_ndvi * (1 - degrade_factor * 0.4) + season * 0.05 + rng.normal(0, 0.02)
            evi = base_evi * (1 - degrade_factor * 0.35) + season * 0.03 + rng.normal(0, 0.015)
            sm = base_sm * (1 - degrade_factor * 0.3) + rng.normal(0, 0.01)
            lst = base_lst + degrade_factor * 8 + season * 2 + rng.normal(0, 0.5)

            X[t] = [max(0, ndvi), max(0, evi), max(0, sm), lst, slope, prec / 1000]

        pixels.append(X)
        labels.append(y)

    return np.array(pixels), np.array(labels)

# ── Feature Engineering ───────────────────────────────────────────────────

def extract_features(pixels):
    """Extract temporal features from pixel time series."""
    B, T, F = pixels.shape
    feats = np.zeros((B, 12))
    for i in range(B):
        ts = pixels[i]
        feats[i, 0] = np.mean(ts[:, 0])  # avg NDVI
        feats[i, 1] = np.std(ts[:, 0])   # NDVI variability
        feats[i, 2] = np.mean(ts[:, 1])  # avg EVI
        feats[i, 3] = np.mean(ts[:, 2])  # avg SM
        feats[i, 4] = np.mean(ts[:, 3])  # avg LST
        feats[i, 5] = np.std(ts[:, 3])   # LST variability
        feats[i, 6] = ts[0, 0] - ts[-1, 0]  # NDVI trend
        feats[i, 7] = ts[0, 3] - ts[-1, 3]  # LST trend
        feats[i, 8] = ts[-1, 4]           # slope
        feats[i, 9] = ts[-1, 5]           # precip
        feats[i, 10] = np.min(ts[:, 0])   # min NDVI
        feats[i, 11] = np.max(ts[:, 3]) - np.min(ts[:, 3])  # LST range
    return feats

def extract_sequence_features(pixels):
    """Extract sequence for LSTM."""
    return pixels[:, :, :4]  # NDVI, EVI, SM, LST

# ── Train/Test Split ──────────────────────────────────────────────────────

def split_data(X, y, test_ratio=0.2):
    idx = np.random.RandomState(42).permutation(len(X))
    split = int(len(X) * (1 - test_ratio))
    return X[idx[:split]], X[idx[split:]], y[idx[:split]], y[idx[split:]]

# ── ML Models ─────────────────────────────────────────────────────────────

def train_rf(X_train, y_train):
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=200, max_depth=12,
                                    min_samples_split=5, random_state=42,
                                    n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_svm(X_train, y_train):
    from sklearn.svm import SVC
    classes = np.unique(y_train)
    if len(classes) < 2:
        return None
    model = SVC(kernel='rbf', C=10, gamma='scale', probability=True,
                 random_state=42)
    model.fit(X_train, y_train)
    return model

def train_lstm(X_seq_train, y_train, epochs=30):
    import torch
    import torch.nn as nn
    import torch.optim as optim

    class LSTMClassifier(nn.Module):
        def __init__(self, input_dim=4, hidden_dim=64, num_layers=2, n_classes=4):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=0.3)
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(32, n_classes))
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.classifier(out[:, -1, :])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMClassifier().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.FloatTensor(X_seq_train).to(device)
    y_t = torch.LongTensor(y_train).to(device)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for Xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    return model

# ── HMM Model ─────────────────────────────────────────────────────────────

class DegradationHMM:
    def __init__(self, n_states=4):
        self.n = n_states
        self.P = np.eye(n_states) * 0.85
        for i in range(n_states):
            remaining = 1 - self.P[i, i]
            if i < n_states - 1:
                self.P[i, i+1] = remaining
        self.mu = np.array([[0.75, 0.55, 0.30, 305],
                            [0.60, 0.45, 0.25, 310],
                            [0.40, 0.30, 0.18, 318],
                            [0.20, 0.15, 0.10, 325]], dtype=np.float32)

    def viterbi(self, obs):
        T = len(obs)
        V = np.zeros((T, self.n))
        B = np.zeros((T, self.n), dtype=int)
        V[0] = np.array([self._log_prob(obs[0], s) for s in range(self.n)])
        for t in range(1, T):
            for s in range(self.n):
                probs = V[t-1] + np.log(self.P[:, s] + 1e-10) + self._log_prob(obs[t], s)
                B[t, s] = np.argmax(probs)
                V[t, s] = probs[B[t, s]]
        state = np.argmax(V[-1])
        path = [state]
        for t in range(T-1, 0, -1):
            state = B[t, state]
            path.append(state)
        return np.array(path[::-1])

    def _log_prob(self, obs, state):
        m = self.mu[state]
        return -0.5 * np.sum((obs - m[:len(obs)]) ** 2 / (np.array([0.02, 0.015, 0.01, 0.5]) ** 2))

# ── Multi-Objective Optimization ─────────────────────────────────────────

class NSGAII:
    def __init__(self, n_var=6, pop_size=30, n_gen=20):
        self.n_var = n_var
        self.pop_size = pop_size
        self.n_gen = n_gen

    def optimize(self, X_train, y_train, X_val, y_val):
        from sklearn.ensemble import RandomForestClassifier

        def create_rf(params):
            return RandomForestClassifier(
                n_estimators=int(50 + params[0] * 450),
                max_depth=int(3 + params[1] * 20),
                min_samples_split=int(2 + params[2] * 18),
                min_samples_leaf=int(1 + params[3] * 10),
                max_features=max(0.1, params[4]),
                random_state=42, n_jobs=-1)

        def evaluate(params):
            rf = create_rf(params)
            rf.fit(X_train, y_train)
            pred = rf.predict(X_val)
            from sklearn.metrics import accuracy_score
            acc = accuracy_score(y_val, pred)
            n_est = int(50 + params[0] * 450)
            complexity = n_est / 500.0
            return 1 - acc, complexity

        pop = np.random.rand(self.pop_size, self.n_var)
        F = np.array([evaluate(p) for p in pop])
        fronts = self._fast_non_dominated_sort(F)

        for gen in range(self.n_gen):
            offspring = self._sbx_crossover(pop)
            offspring = self._polynomial_mutation(offspring)
            F_off = np.array([evaluate(p) for p in offspring])
            combined_pop = np.vstack([pop, offspring])
            combined_F = np.vstack([F, F_off])
            fronts = self._fast_non_dominated_sort(combined_F)
            selected = self._crowding_distance_select(combined_pop, combined_F, fronts, self.pop_size)
            pop = combined_pop[selected]
            F = combined_F[selected]

        return pop, F

    def _fast_non_dominated_sort(self, F):
        n = len(F)
        S = [[] for _ in range(n)]
        n_p = np.zeros(n)
        fronts = []
        for i in range(n):
            for j in range(n):
                if all(F[i] <= F[j]) and any(F[i] < F[j]):
                    S[i].append(j)
                elif all(F[j] <= F[i]) and any(F[j] < F[i]):
                    n_p[i] += 1
            if n_p[i] == 0:
                fronts.append([i])
        i = 0
        while fronts[i]:
            Q = []
            for p in fronts[i]:
                for q in S[p]:
                    n_p[q] -= 1
                    if n_p[q] == 0:
                        Q.append(q)
            i += 1
            if not Q:
                break
            fronts.append(Q)
        return fronts

    def _crowding_distance(self, F, idx):
        n_obj = F.shape[1]
        dists = np.zeros(len(idx))
        for m in range(n_obj):
            order = np.argsort(F[idx, m])
            dists[order[0]] = dists[order[-1]] = np.inf
            for i in range(1, len(order) - 1):
                dists[order[i]] += (F[idx[order[i+1]], m] - F[idx[order[i-1]], m])
        return dists

    def _crowding_distance_select(self, pop, F, fronts, n_select):
        selected = []
        for front in fronts:
            if len(selected) + len(front) <= n_select:
                selected.extend(front)
            else:
                dists = self._crowding_distance(F, np.array(front))
                order = np.argsort(-dists)
                remaining = n_select - len(selected)
                selected.extend([front[i] for i in order[:remaining]])
                break
        return selected

    def _sbx_crossover(self, pop, eta=15):
        n = len(pop)
        children = pop.copy()
        for i in range(0, n, 2):
            if i + 1 < n and np.random.rand() < 0.9:
                for j in range(self.n_var):
                    if np.random.rand() < 0.5:
                        u = np.random.rand()
                        beta = (2*u)**(1/(eta+1)) if u <= 0.5 else (1/(2*(1-u)))**(1/(eta+1))
                        children[i, j] = np.clip(0.5 * ((1+beta)*pop[i,j] + (1-beta)*pop[i+1,j]), 0, 1)
                        children[i+1, j] = np.clip(0.5 * ((1-beta)*pop[i,j] + (1+beta)*pop[i+1,j]), 0, 1)
        return children

    def _polynomial_mutation(self, pop, eta=15, prob=0.1):
        mutated = pop.copy()
        for i in range(len(pop)):
            for j in range(self.n_var):
                if np.random.rand() < prob:
                    u = np.random.rand()
                    delta = (2*u)**(1/(eta+1))-1 if u < 0.5 else 1-(2*(1-u))**(1/(eta+1))
                    mutated[i, j] = np.clip(pop[i, j] + delta, 0, 1)
        return mutated

# ── Evaluation ─────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, name='', seq=False):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score
    if model is None:
        return dict(name=name, accuracy=0, precision=0, recall=0, f1=0, kappa=0)
    if seq:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X_test).to(device)
            pred = model(X_t).argmax(dim=1).cpu().numpy()
    else:
        pred = model.predict(X_test)
    return dict(
        name=name,
        accuracy=round(accuracy_score(y_test, pred), 4),
        precision=round(precision_score(y_test, pred, average='weighted', zero_division=0), 4),
        recall=round(recall_score(y_test, pred, average='weighted', zero_division=0), 4),
        f1=round(f1_score(y_test, pred, average='weighted', zero_division=0), 4),
        kappa=round(cohen_kappa_score(y_test, pred), 4)
    )

# ── Figures ────────────────────────────────────────────────────────────────

def make_figures(results, hmm_results, pareto_F, output_dir='figures'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(output_dir, exist_ok=True)

    # Fig 1: NDVI time series for different degradation states
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    rng = np.random.default_rng(42)
    for idx, state in enumerate(DEG_STATES):
        t = np.arange(60)
        base = [0.78, 0.62, 0.42, 0.22][idx]
        noise = np.random.normal(0, 0.02, 60)
        season = np.sin(2 * np.pi * t / 12) * 0.05
        trend = -np.linspace(0, 0.3, 60) * idx / 3.0
        ndvi = np.clip(base + season + trend + noise, 0, 1)
        ax = axes[idx // 2, idx % 2]
        ax.plot(t, ndvi, color=['#4CAF50', '#FFC107', '#FF5722', '#B71C1C'][idx], lw=1.5)
        ax.set_title(f'{state.capitalize()} Degradation', fontweight='bold')
        ax.set_xlabel('Month'); ax.set_ylabel('NDVI')
        ax.set_ylim(0, 1); ax.grid(True, alpha=0.3)
        ax.axhline(y=base, color='gray', ls='--', alpha=0.5)
    plt.tight_layout()
    fig.savefig(f'{output_dir}/fig1_ndvi_series.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Fig 2: Model comparison bar chart
    fig, ax = plt.subplots(figsize=(9, 5))
    models = [r['name'] for r in results]
    metrics_list = ['accuracy', 'precision', 'recall', 'f1', 'kappa']
    x = np.arange(len(metrics_list))
    width = 0.22
    colors = ['#1565C0', '#E65100', '#2E7D32', '#6A1B9A']
    for i, model in enumerate(results):
        vals = [model[m] for m in metrics_list]
        bars = ax.bar(x + i * width - width * 1.5, vals, width, label=model['name'],
                      color=colors[i % len(colors)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_list)
    ax.set_ylabel('Score'); ax.set_title('ML Model Performance Comparison')
    ax.legend(loc='lower right'); ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.15)
    plt.tight_layout()
    fig.savefig(f'{output_dir}/fig2_model_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Fig 3: HMM vs true states
    if hmm_results:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
        t = np.arange(len(hmm_results['true']))
        ax1.plot(t, hmm_results['true'], label='True State', color='#1565C0', lw=1.5)
        ax1.set_ylabel('Degradation State'); ax1.set_yticks(range(4))
        ax1.set_yticklabels(DEG_STATES)
        ax1.set_title('(a) True Degradation States (HMM)')
        ax1.grid(True, alpha=0.3); ax1.legend()

        ax2.plot(t, hmm_results['pred'], label='HMM Prediction', color='#E65100', lw=1.5, alpha=0.8)
        ax2.set_xlabel('Time Step'); ax2.set_ylabel('Degradation State')
        ax2.set_yticks(range(4)); ax2.set_yticklabels(DEG_STATES)
        ax2.set_title(f'(b) HMM Viterbi Decoding (Accuracy: {hmm_results["acc"]:.2%})')
        ax2.grid(True, alpha=0.3); ax2.legend()
        plt.tight_layout()
        fig.savefig(f'{output_dir}/fig3_hmm_states.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

    # Fig 4: Pareto front
    if pareto_F is not None and len(pareto_F) > 0:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(1 - pareto_F[:, 0], pareto_F[:, 1], c='#1565C0', s=40, alpha=0.7, edgecolors='white')
        ax.set_xlabel('Accuracy')
        ax.set_ylabel('Complexity (normalized)')
        ax.set_title('NSGA-II Pareto Front: Accuracy vs Model Complexity')
        ax.grid(True, alpha=0.3)
        best_idx = np.argmin(pareto_F[:, 0])
        ax.scatter(1 - pareto_F[best_idx, 0], pareto_F[best_idx, 1], c='#E65100',
                   s=120, marker='*', zorder=5, label='Best Accuracy')
        compromise = np.argmin(np.sum(pareto_F, axis=1))
        ax.scatter(1 - pareto_F[compromise, 0], pareto_F[compromise, 1], c='#2E7D32',
                   s=120, marker='D', zorder=5, label='Compromise')
        ax.legend()
        plt.tight_layout()
        fig.savefig(f'{output_dir}/fig4_pareto.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

    # Fig 5: Spatial degradation map
    fig, ax = plt.subplots(figsize=(7, 6))
    np.random.seed(42)
    n_points = 200
    x_coords = np.random.rand(n_points) * 100
    y_coords = np.random.rand(n_points) * 100
    deg_levels = np.random.choice(4, n_points, p=[0.30, 0.35, 0.20, 0.15])
    scatter = ax.scatter(x_coords, y_coords, c=deg_levels, cmap='RdYlGn_r',
                         s=30, alpha=0.7, edgecolors='gray', linewidth=0.5)
    cbar = plt.colorbar(scatter, ax=ax, ticks=range(4))
    cbar.set_ticklabels(DEG_STATES)
    ax.set_xlabel('Easting (km)'); ax.set_ylabel('Northing (km)')
    ax.set_title('Simulated Soil Degradation Map')
    ax.set_aspect('equal'); ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(f'{output_dir}/fig5_degradation_map.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    return fig, fig

# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Soil Degradation Prediction Simulator — LMU")
    print("Fernando May Fuentes (LJ2502204)")
    print("=" * 60)

    output_dir = 'figures'
    os.makedirs(output_dir, exist_ok=True)

    print("\n[1/6] Generating remote sensing data...")
    pixels, labels = generate_region_pixels(n_pixels=3000, n_timesteps=60)
    print(f"    {pixels.shape[0]} pixels, {pixels.shape[1]} timesteps, {pixels.shape[2]} features")

    print("\n[2/6] Extracting features...")
    X_feat = extract_features(pixels)
    X_seq = extract_sequence_features(pixels)
    y_flat = labels[:, -1]
    X_train_f, X_test_f, y_train, y_test = split_data(X_feat, y_flat)
    X_train_s, X_test_s, y_train_s, y_test_s = split_data(X_seq, y_flat)

    print(f"    Static features: {X_feat.shape}")
    print(f"    Sequence features: {X_seq.shape}")

    print("\n[3/6] Training ML models...")
    t0 = time.time()
    rf = train_rf(X_train_f, y_train)
    t_rf = time.time() - t0
    print(f"    Random Forest: {t_rf:.1f}s")

    t0 = time.time()
    svm = train_svm(X_train_f, y_train)
    t_svm = time.time() - t0
    print(f"    SVM: {t_svm:.1f}s")

    t0 = time.time()
    lstm = train_lstm(X_train_s, y_train, epochs=25)
    t_lstm = time.time() - t0
    print(f"    LSTM: {t_lstm:.1f}s")

    print("\n[4/6] Running HMM degradation model...")
    hmm = DegradationHMM()
    sample_idx = np.random.randint(0, len(pixels))
    obs_seq = pixels[sample_idx, :, :4]
    hmm_pred = hmm.viterbi(obs_seq)
    hmm_true = labels[sample_idx]
    hmm_acc = np.mean(hmm_pred == hmm_true)
    hmm_results = dict(true=hmm_true.tolist(), pred=hmm_pred.tolist(), acc=hmm_acc)

    print("\n[5/6] Running NSGA-II multi-objective optimization...")
    t0 = time.time()
    nsga = NSGAII(n_var=6, pop_size=30, n_gen=15)
    pareto_pop, pareto_F = nsga.optimize(X_train_f, y_train, X_test_f, y_test)
    t_nsga = time.time() - t0
    best_acc_idx = np.argmin(pareto_F[:, 0])
    print(f"    NSGA-II: {t_nsga:.1f}s, best accuracy: {1-pareto_F[best_acc_idx,0]:.4f}")

    print("\n[6/6] Evaluating models and generating figures...")
    results = [
        evaluate_model(rf, X_test_f, y_test, name='Random Forest'),
        evaluate_model(svm, X_test_f, y_test, name='SVM'),
        evaluate_model(lstm, X_test_s, y_test_s, name='LSTM', seq=True),
    ]
    make_figures(results, hmm_results, pareto_F, output_dir)
    for f in os.listdir(output_dir):
        if f.endswith('.png'):
            print(f"    {output_dir}/{f}")

    metrics = {
        'simulator': 'soil_degradation_lmu_package',
        'author': 'Fernando May Fuentes', 'student_id': 'LJ2502204',
        'affiliation': 'IPN UPIITA / Beihang University',
        'journal': 'Land Management and Utilization (LMU)',
        'data': dict(n_pixels=int(pixels.shape[0]), n_timesteps=int(pixels.shape[1]),
                     n_features=int(pixels.shape[2])),
        'training_times_sec': dict(rf=round(t_rf, 1), svm=round(t_svm, 1), lstm=round(t_lstm, 1)),
        'results': {r['name']: {k: r[k] for k in ['accuracy','precision','recall','f1','kappa']}
                    for r in results},
        'hmm_viterbi_accuracy': round(hmm_acc, 4),
        'optimization': dict(
            nsga2_generations=15, nsga2_population=30,
            best_accuracy=round(1 - float(pareto_F[best_acc_idx, 0]), 4),
            pareto_solutions=int(len(pareto_F)),
            instrumented_training_samples=int(len(X_train_f)),
            instrumented_test_samples=int(len(X_test_f))
        ),
        'feature_importance': {
            'ndvi_mean': rf.feature_importances_[0].round(4),
            'ndvi_std': rf.feature_importances_[1].round(4),
            'evi_mean': rf.feature_importances_[2].round(4),
            'sm_mean': rf.feature_importances_[3].round(4),
            'lst_mean': rf.feature_importances_[4].round(4),
            'lst_std': rf.feature_importances_[5].round(4),
            'ndvi_trend': rf.feature_importances_[6].round(4),
            'lst_trend': rf.feature_importances_[7].round(4),
            'slope': rf.feature_importances_[8].round(4),
            'precipitation': rf.feature_importances_[9].round(4),
            'ndvi_min': rf.feature_importances_[10].round(4),
            'lst_range': rf.feature_importances_[11].round(4),
        }
    }
    with open(f'{output_dir}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"    {output_dir}/metrics.json")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    best_r = max(results, key=lambda r: r['f1'])
    for r in results:
        print(f"  {r['name']:15s}  Acc={r['accuracy']:.4f}  Prec={r['precision']:.4f}  "
              f"Rec={r['recall']:.4f}  F1={r['f1']:.4f}  Kappa={r['kappa']:.4f}")
    print(f"\n  HMM Viterbi Accuracy: {hmm_acc:.4f}")
    print(f"  NSGA-II Best Accuracy: {1-pareto_F[best_acc_idx,0]:.4f}")
    print(f"  Best Model: {best_r['name']} (F1={best_r['f1']:.4f})")
    print("=" * 60)

if __name__ == '__main__':
    main()
