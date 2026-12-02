// The device profile: settings this browser keeps for this phone only.
//   Setel (the Tune mode) writes threads, input sizes and station settings.
//   /optimize writes which model versions to use (FP32 or int8) and what it measured.
// Each page changes only its own part, so one never wipes out the other.
export const PROFILE_KEY = 'pct-profile';

const SETEL_KEYS = ['threads', 'det', 'station'];
const OPTIMIZE_KEYS = ['models', 'optimize'];
export const PROFILE_PARTS = { setel: SETEL_KEYS, optimize: OPTIMIZE_KEYS };

const cores = () => navigator.hardwareConcurrency || null;

// Threads when nothing was measured: all cores on small phones, half on big chips.
export function defaultThreads() {
  const hc = navigator.hardwareConcurrency || 1;
  if (hc <= 4) return hc;
  return Math.min(8, Math.max(4, Math.floor(hc / 2)));
}

// A profile only counts on the device it was made for (same core count).
export function loadProfile() {
  try {
    const p = JSON.parse(localStorage.getItem(PROFILE_KEY) || 'null');
    if (p && p.v === 1 && (!p.cores || p.cores === cores())) return p;
  } catch { /* nothing saved */ }
  return null;
}

// Merge `patch` into the profile (`base`, else the saved one); `drop` names a part
// to forget ('setel' or 'optimize'). Returns the new profile, or null when empty.
export function saveProfile(patch = {}, { drop, base } = {}) {
  const p = { ...(base ?? loadProfile() ?? {}), ...patch, v: 1, cores: cores(), at: Date.now() };
  for (const k of PROFILE_PARTS[drop] || []) delete p[k];
  const left = [...SETEL_KEYS, ...OPTIMIZE_KEYS].some((k) => p[k] != null);
  try {
    if (left) localStorage.setItem(PROFILE_KEY, JSON.stringify(p));
    else localStorage.removeItem(PROFILE_KEY);
  } catch { /* private mode: still used until the page closes */ }
  return left ? p : null;
}
