import streamlit as st
import locale
import os
import re
import json

# Detect user's locale for consistent number formatting
# We'll use European format (comma as decimal) if detected, otherwise US format
def get_user_locale_decimal():
    """Detect if user's system uses comma as decimal separator."""
    try:
        # Check current locale
        current_locale = locale.getlocale(locale.LC_NUMERIC)
        if current_locale and current_locale[0]:
            loc = current_locale[0].lower()
            # European locales that use comma
            european_locales = ['nl', 'de', 'fr', 'es', 'it', 'pt', 'be', 'pl', 'cs', 'sk', 'hu', 'ro', 'bg', 'hr', 'sl', 'et', 'lv', 'lt', 'fi', 'sv', 'da', 'no', 'el', 'tr', 'ru', 'uk']
            for euro_loc in european_locales:
                if euro_loc in loc:
                    return ','
    except:
        pass
    
    # Also check environment
    for env_var in ['LC_NUMERIC', 'LC_ALL', 'LANG']:
        env_val = os.environ.get(env_var, '').lower()
        if env_val:
            european_locales = ['nl', 'de', 'fr', 'es', 'it', 'pt', 'be', 'pl', 'cs', 'sk', 'hu', 'ro', 'bg', 'hr', 'sl', 'et', 'lv', 'lt', 'fi', 'sv', 'da', 'no', 'el', 'tr', 'ru', 'uk']
            for euro_loc in european_locales:
                if euro_loc in env_val:
                    return ','
    return '.'

# Store the decimal separator to use throughout the app
DECIMAL_SEP = get_user_locale_decimal()

def format_number(value, decimals=1):
    """Format a number with the appropriate decimal separator for consistency."""
    if DECIMAL_SEP == ',':
        return f"{value:.{decimals}f}".replace('.', ',')
    return f"{value:.{decimals}f}"

def format_number_auto(value):
    """Format a number with automatic decimal places."""
    if isinstance(value, int) or (isinstance(value, float) and value == int(value)):
        return str(int(value))
    if DECIMAL_SEP == ',':
        return f"{value:.2f}".replace('.', ',')
    return f"{value:.2f}"

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import traceback
from contextlib import contextmanager
from itertools import combinations, groupby
from collections import Counter
from scipy.spatial.distance import cdist, euclidean, squareform
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Import analysis modules
from modules import association_rules, clustering, sequence_analysis, outlier_detection, utils, pdp_analysis
from modules import browser_storage
try:                                     # optional: the local A2 viewer component may not be deployed
    from modules import local_a2_viewer
except ImportError:
    local_a2_viewer = None
from modules import navigation
from modules import pdp_reference_systems
from modules import point_size_clustering as psc
from modules import modelling_ui, modelling_io
import pdp_reference_ui

# Settings saved in the browser and restored on the next visit (session-state keys)
# These are also the settings that "Copy / import settings" exchanges.
PERSISTED_SETTINGS = ['court_type', 'show_court_background', 'sidebar_configs', 'sidebar_objects',
                      'analysis_method', 'visual_start', 'visual_end', 'visual_agg_type', 'visual_temp_res',
                      'anim_speed', 'anim_smooth', 'anim_interp_steps',
                      'pdp_reference_system', 'pdp_c4_estimator']
COURT_OPTIONS = ["No selection", "Football", "Tennis"]
ANALYSIS_METHODS = ["Visual Exploration", "Clustering", "Association Rules", "Sequence Analysis",
                    "PDP Analysis", "Outlier Detection", "Heat Maps", "Extra"]
SETTINGS_FORMAT = 'samtool-settings'
SETTINGS_VERSION = 1


def widget_default(key, value):
    """Pass a widget's default only when its key has no value yet (restored or imported)."""
    return {} if key in st.session_state else {'value': value}


CLUSTERING_RESULT_KEYS = ('distance_matrix', 'trajectory_ids', 'features_df', 'trajectories', 'linkage_matrix',
                          'cluster_labels', 'n_clusters')


def clear_clustering_results():
    """Remove clustering results so nothing from an earlier computation stays visible or downloadable."""
    s = st.session_state
    for key in CLUSTERING_RESULT_KEYS:
        s[key] = None
    s.pop('clustering_run', None)
    s.pop('fig_3d_cluster', None)


def store_clustering_run(df, signature, method, configs, objects, start, end, features,
                         distance_matrix, trajectory_ids, trajectories, features_df=None):
    """Keep the results of a successful computation together with the inputs that produced them."""
    s = st.session_state
    clear_clustering_results()
    # One hierarchy per run: dendrogram, memberships, cluster-count evaluation and exports all cut this one
    linkage_matrix = clustering.build_linkage(distance_matrix, method, trajectory_ids)
    s.distance_matrix, s.trajectory_ids = distance_matrix, trajectory_ids
    s.trajectories, s.features_df = trajectories, features_df
    s.linkage_matrix = linkage_matrix
    s.clustering_run = {
        'signature': signature, 'run_id': clustering.run_id(signature), 'method': method,
        'linkage': clustering.linkage_for(method), 'linkage_matrix': linkage_matrix,
        'features': list(features or ()), 'configs': list(configs), 'objects': list(objects),
        'start': float(start), 'end': float(end), 'fingerprint': signature[0],
        'filename': s.get('filename') or 'unknown file',
        'computed_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'trajectory_ids': list(trajectory_ids),
        # (x, y, tst) per trajectory for the raw-feature and segment-speed views (all methods)
        'positions': clustering.run_positions(df, configs, objects, start, end, trajectory_ids),
        'trajectory_lengths': [int(len(t)) for t in trajectories],
        # Does the selected representation distinguish the trajectories at all? (documented relative tolerance)
        'variation': clustering.assess_input_variation(distance_matrix, method, trajectories, features_df),
    }


# Start/End time inputs of the analysis sections (session-state keys)
TIME_RANGE_KEYS = [('visual_start', 'visual_end'), ('2sa_start', '2sa_end'), ('seq_start', 'seq_end'),
                   ('pdp_start', 'pdp_end'), ('clustering_start', 'clustering_end'), ('extra_start', 'extra_end'),
                   ('ar_start', 'ar_end'), ('od_start', 'od_end')]
# Results and selections that belong to one dataset (cleared when another dataset is opened)
DATASET_RESULT_KEYS = ['pdp_results_all', 'pdp_run_signature', 'pdp_run_settings', 'pdp_config_ids', 'pdp_failure',
                       'pdp_last_run_report', 'variant_comparison_results', 'cluster_quality_metrics',
                       'pdp_cluster_labels', 'pdp_linkage_matrix', 'pdp_viz_configs', '_pdp_viz_configs_choice',
                       'pdp_manual_points', 'pdp_external_points', 'distance_matrix', 'trajectory_ids',
                       'cluster_labels', '_pdp_ref_channels', '_pdp_ref_dataset', 'pdp_reference_override',
                       'pdp_reference_ack', '_pdp_explorer_open', '_pdp_explorer_snapshot', 'clustering_run', 'clustering_method', 'features_df', 'trajectories',
                       'linkage_matrix', 'n_clusters']


# Choices kept while their widgets are not drawn (Streamlit otherwise returns hidden widgets to their
# defaults, e.g. after switching analysis method)
KEPT_CHOICES = [key for pair in TIME_RANGE_KEYS for key in pair] + ['pdp_window', 'pdp_variants', 'pdp_use_external',
                                                                    'pdp_reference_system', 'pdp_c4_estimator']
# Buffer/Rough per descriptor of the R/C reference systems (kept while another system is selected)
# Sequence Analysis: encoding, zone grid, L/H and custom-encoding settings, pattern search and comparison
SEQUENCE_KEPT_CHOICES = ['seq_encoding', 'seq_grid_rows', 'seq_grid_cols', 'seq_compress', 'seq_type',
                         'seq_bounds_mode', 'seq_bound_0', 'seq_bound_1', 'seq_bound_2', 'seq_bound_3',
                         'seq_step_threshold', 'seq_step_compress', 'seq_step_pattern', 'seq_step_mode',
                         'seq_step_compare', 'seq_custom_feature', 'seq_custom_cuts', 'seq_custom_labels',
                         'seq_custom_pattern', 'seq_custom_mode', 'seq_show_standard']
KEPT_CHOICES += SEQUENCE_KEPT_CHOICES
KEPT_CHOICES += [f'pdp_ref_{kind}_{d}' for kind in ('buffer', 'rough')
                 for d in sorted({d for ids in pdp_reference_systems.DESCRIPTOR_ORDER.values() for d in ids})]
# Reference-system explorer: systems and mapped channels (otherwise lost while outdated results hide the explorer)
KEPT_CHOICES += ['pdp_xs_spec_a', 'pdp_xs_spec_b', 'pdp_xe_spec']
KEPT_CHOICES += [f'{prefix}_chan_{side}_{system}' for prefix in ('pdp_xs', 'pdp_mm') for side in ('a', 'b')
                 for system in pdp_reference_systems.SYSTEMS]


def keep_choices_across_views():
    """At the start of a run, re-assign kept choices so Streamlit keeps them while their widget is hidden."""
    s = st.session_state
    for key in KEPT_CHOICES:
        if key in s:
            s[key] = s[key]


def apply_opening_baseline(df):
    """
    The settings a dataset opens with; applied once when a dataset is opened or replaced (also when
    restored from the browser) and by "Reset settings to defaults". Uses the data's own timestamps.
    """
    s = st.session_state
    t_min, t_max = float(df['tst'].min()), float(df['tst'].max())
    for start_key, end_key in TIME_RANGE_KEYS:
        s[start_key], s[end_key] = t_min, t_max
    config_sources = sorted(df['config_source'].drop_duplicates().tolist(), key=config_sort_key)
    objects = sorted(df['obj'].unique())
    s.config_sources = config_sources
    s.shared_selected_configs = s.sidebar_configs = list(config_sources)
    s.shared_selected_objects = s.sidebar_objects = list(objects[:min(5, len(objects))])
    s.widgets_synced = True
    s.analysis_method = 'Visual Exploration'
    s.visual_agg_type = 'none'
    s.show_court_background = False
    s.court_type = 'No selection'
    s.pdp_variants = ['Fundamental']
    s.pdp_use_external = False
    s.pdp_reference_system = pdp_reference_systems.DEFAULT_SYSTEM      # G2: the existing Cartesian baseline
    s.pdp_c4_estimator = pdp_reference_systems.DEFAULT_ESTIMATOR        # mean flow paths; median is the comparison
    s.pdp_window = min(3, int(df['tst'].nunique()))
    for key in DATASET_RESULT_KEYS:
        s.pop(key, None)
    s.pdp_distance_matrix = None
    browser_storage.discard_pending_settings()      # saved settings never override the opening baseline


def init_time_range(start_key, end_key, min_time, max_time):
    """
    Give a Start/End pair its initial value (data minimum and maximum) only when it has none, before
    the widgets are created, so the widgets never receive defaults that override a user's choice.
    """
    s = st.session_state
    if not isinstance(s.get(start_key), (int, float)) or not min_time <= s[start_key] <= max_time:
        s[start_key] = float(min_time)
    if not isinstance(s.get(end_key), (int, float)) or not min_time <= s[end_key] <= max_time:
        s[end_key] = float(max_time)


def time_range_valid(start_time, end_time):
    """Show a clear message when Start is after End (neither value is changed)."""
    if start_time > end_time:
        st.error(f"Start time ({start_time:g}) is after End time ({end_time:g}). Correct the time range "
                 "before computing.")
        return False
    return True


def render_step_sequences(df):
    """
    Sequence Analysis, movement-step encoding: one token per step between consecutive positions (sorted by tst),
    L when the Euclidean displacement is below the threshold and H when it is at least the threshold.
    Everything is recalculated from the current inputs on every change, so no earlier result can stay visible.
    """
    configs = st.session_state.shared_selected_configs
    objects = st.session_state.shared_selected_objects
    window = sequence_analysis.time_window_inputs(st, df, "seq_start", "seq_end")
    c3, c4 = st.columns(2)
    threshold = c3.number_input("Threshold (m)", min_value=0.0,
                                **widget_default("seq_step_threshold", sequence_analysis.STEP_THRESHOLD_M),
                                step=0.1, format="%.2f", key="seq_step_threshold",
                                help="L: displacement < threshold; H: displacement ≥ threshold.")
    compress = c4.checkbox("Run-length compression", **widget_default("seq_step_compress", False),
                           key="seq_step_compress",
                           help="Off by default: LLH stays LLH. On: repeated tokens are merged (LLH → LH).")
    if window is None:
        return
    start_time, end_time = window
    st.caption(sequence_analysis.time_window_text(
        start_time, end_time, sequence_analysis.select_window(df, configs, objects, start_time, end_time)))
    if not configs or not objects:
        st.warning("Please select at least one configuration and one object.")
        return
    flag_shared_input_changes(df, configs, objects)

    steps = sequence_analysis.step_table(df, configs, objects, start_time, end_time)
    if steps.empty:
        st.warning("No steps in this selection: each trajectory needs at least two positions in the time range.")
        return
    steps, seqs = sequence_analysis.step_sequences(steps, threshold, compress)
    settings = (f"threshold {threshold:g} m (L < {threshold:g} m ≤ H) · "
                f"{'run-length compressed' if compress else 'no compression'} · tst {start_time:g}–{end_time:g} · "
                f"objects {', '.join(map(str, objects))} · {len(seqs)} trajectories")
    tag = f"thr{threshold:g}m_{'compressed' if compress else 'uncompressed'}_tst{start_time:g}-{end_time:g}"
    st.caption("Settings: " + settings)

    st.subheader("Step distances and tokens")
    st.dataframe(steps, use_container_width=True, hide_index=True, height=300,
                 column_config={'Distance_m': st.column_config.NumberColumn('Distance_m', format="%.6f")})
    st.caption("Distances are shown to six decimals; the downloads keep full precision. Positions are sorted by tst "
               "within each configuration and object; six positions give five steps.")

    st.subheader("Sequences")
    st.dataframe(seqs.drop(columns=['Distances_m']), use_container_width=True, hide_index=True)

    st.subheader("Pattern frequency")
    p1, p2 = st.columns(2)
    pattern_text = p1.text_input("Pattern", **widget_default("seq_step_pattern", "L H"), key="seq_step_pattern",
                                 help="Tokens in order, e.g. 'L H' or 'H L'. Spaces, commas and arrows are ignored.")
    mode = p2.radio("Matching", ["Ordered, gaps allowed", "Token co-occurrence (order ignored)"],
                    key="seq_step_mode",
                    help="Each trajectory counts at most once.")
    p2.caption("Ordered matching needs the tokens in this order (other tokens may lie in between), whereas token "
               "co-occurrence only needs each token somewhere in the sequence, so HL also matches the pattern L H.")
    pattern = sequence_analysis.parse_pattern(pattern_text)
    seq_map = dict(zip(seqs['Trajectory'], seqs['Sequence']))
    ordered = mode.startswith("Ordered")
    supporting, k, n, freq = sequence_analysis.pattern_support(seq_map, pattern, ordered)
    if not pattern:
        st.info("Enter a pattern of one or more tokens.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Supporting trajectories", k)
        m2.metric("Trajectories (denominator)", n)
        m3.metric("Relative frequency", f"{k}/{n} = {freq:.3f}")
        st.write("Supporting: " + (", ".join(supporting) if supporting else "none"))
        render_sequence_actions(configs, objects, window, supporting, ' '.join(pattern), mode,
                                "L/H " + settings, (threshold, compress, ' '.join(pattern), mode), "lh")

    standard = []
    for label, pat, ordd in (("L followed by H (gaps allowed)", ['L', 'H'], True),
                             ("H followed by L (gaps allowed)", ['H', 'L'], True),
                             ("L and H co-occur (order ignored)", ['L', 'H'], False)):
        sup, kk, nn, ff = sequence_analysis.pattern_support(seq_map, pat, ordd)
        standard.append({'Pattern': label, 'Count': kk, 'Denominator': nn, 'Fraction': f"{kk}/{nn}",
                         'Relative_Frequency': ff, 'Supporting_Trajectories': ', '.join(sup)})
    standard_df = pd.DataFrame(standard)

    # Pattern-frequency chart: the entered pattern next to the standard patterns, same denominator.
    # The standard comparisons can be hidden while exploring an own pattern (Part D needs them: one click back).
    show_standard = st.toggle("Show standard comparison patterns (L then H, H then L, L and H)",
                              **widget_default("seq_show_standard", True), key="seq_show_standard")
    chart_df = standard_df[['Pattern', 'Count', 'Denominator', 'Fraction', 'Relative_Frequency']].copy()
    if not show_standard:
        chart_df = chart_df.iloc[0:0]
        st.caption("Standard comparison patterns hidden. Switch the toggle on to show the two ordered comparisons "
                   "(L followed by H, H followed by L) used in Part D; their download stays available below.")
    if pattern:
        chart_df = pd.concat([pd.DataFrame([{
            'Pattern': f"Entered: {' '.join(pattern)} ({'ordered' if ordered else 'order ignored'})",
            'Count': k, 'Denominator': n, 'Fraction': f"{k}/{n}", 'Relative_Frequency': freq}]), chart_df],
            ignore_index=True)
    st.markdown("**Pattern frequency chart**")
    fig_freq = go.Figure(go.Bar(
        x=chart_df['Relative_Frequency'], y=chart_df['Pattern'], orientation='h',
        text=[f"{fr} = {v:.3f}" for fr, v in zip(chart_df['Fraction'], chart_df['Relative_Frequency'])],
        textposition='auto', marker_color='#4C78A8',
        hovertemplate='%{y}<br>Relative frequency %{x:.3f}<extra></extra>'))
    fig_freq.update_layout(title=f"Pattern frequency ({settings})", xaxis=dict(title='Relative frequency',
                           range=[0, 1]), yaxis=dict(autorange='reversed'), height=120 + 60 * len(chart_df),
                           margin=dict(l=10, r=10, t=60, b=40), title_font_size=12)
    render_interactive_chart(fig_freq)
    st.download_button("Download chart data (CSV)", chart_df.to_csv(index=False, float_format='%.17g'),
                       f"lh_pattern_frequency_{tag}.csv", "text/csv", key="dl_lh_freq_chart")

    if show_standard:
        st.markdown("**Standard patterns**")
        st.dataframe(standard_df, use_container_width=True, hide_index=True,
                     column_config={'Relative_Frequency': st.column_config.NumberColumn('Relative_Frequency',
                                                                                        format="%.3f")})

    # Step-by-step comparison of chosen trajectories
    st.subheader("Step-by-step L/H comparison")
    trajectories = list(seqs['Trajectory'])
    kept = st.session_state.get("seq_step_compare")
    if kept is not None:                         # keep the chosen trajectories that still exist in this selection
        st.session_state.seq_step_compare = [t for t in kept if t in trajectories]
    chosen = st.multiselect("Trajectories to compare", trajectories, key="seq_step_compare",
                            **({} if kept is not None else {'default': trajectories[:2]}))
    if chosen:
        sel = steps.assign(Trajectory=steps['Configuration'] + '_obj' + steps['Object'].astype(str))
        sel = sel[sel['Trajectory'].isin(chosen)]
        fig_cmp = go.Figure()
        for tid in chosen:
            g = sel[sel['Trajectory'] == tid]
            fig_cmp.add_trace(go.Scatter(
                x=g['Step'], y=g['Distance_m'], mode='lines+markers+text', name=f"{tid}: {seq_map.get(tid, '')}",
                text=g['Token'], textposition='top center', marker=dict(size=9),
                hovertemplate=tid + '<br>Step %{x}<br>%{y:.6f} m → %{text}<extra></extra>'))
        fig_cmp.add_hline(y=threshold, line_dash='dash', line_color='grey',
                          annotation_text=f"threshold {threshold:g} m (at or above: H)")
        fig_cmp.update_layout(title=f"Step distances and tokens ({settings})", xaxis=dict(title='Step', dtick=1),
                              yaxis_title='Step distance (m)', height=450, title_font_size=12)
        render_interactive_chart(fig_cmp)
        compare = sel.pivot_table(index='Trajectory', columns='Step', values='Token', aggfunc='first').reindex(chosen)
        compare.columns = [f"Step {c}" for c in compare.columns]
        compare.insert(0, 'Sequence', [seq_map.get(t, '') for t in compare.index])
        st.dataframe(compare, use_container_width=True)
        st.caption("Tokens per step before any run-length compression; the Sequence column follows the "
                   "compression setting.")
        st.download_button("Download comparison (CSV)",
                           sel.to_csv(index=False, float_format='%.17g'),
                           f"lh_step_comparison_{tag}.csv", "text/csv", key="dl_lh_compare")

    results = seqs[['Configuration', 'Object', 'Trajectory', 'Sequence']].copy()
    results['Pattern'] = ' '.join(pattern)
    results['Matching'] = mode
    results['Supports_Pattern'] = results['Trajectory'].isin(supporting)
    results['Threshold_m'] = threshold
    results['Compressed'] = compress
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Download step distances (CSV)", steps.to_csv(index=False, float_format='%.17g'),
                       f"lh_step_distances_{tag}.csv", "text/csv", key="dl_lh_steps")
    d2.download_button("Download sequences (CSV)", seqs.to_csv(index=False, float_format='%.17g'),
                       f"lh_sequences_{tag}.csv", "text/csv", key="dl_lh_sequences")
    d3.download_button("Download pattern result (CSV)", results.to_csv(index=False, float_format='%.17g'),
                       f"lh_pattern_{''.join(pattern) or 'none'}_{'ordered' if ordered else 'unordered'}_{tag}.csv",
                       "text/csv", key="dl_lh_pattern")
    d4.download_button("Download standard patterns (CSV)", standard_df.to_csv(index=False, float_format='%.17g'),
                       f"lh_standard_patterns_{tag}.csv", "text/csv", key="dl_lh_standard")
    st.caption("All tables and downloads are recalculated from the current settings whenever an input changes.")

    with st.expander("Custom encoding (experimental)", expanded=False):
        render_custom_encoding(df, configs, objects, window, compress)


def flag_shared_input_changes(df, configs, objects):
    """Say which shared inputs changed since Sequence Analysis was last shown (results are recomputed)."""
    current = {'dataset': clustering.data_fingerprint(df), 'configurations': tuple(sorted(map(str, configs))),
               'objects': tuple(sorted(map(str, objects)))}
    changed = navigation.shared_inputs_changed(current)
    if changed:
        st.warning("Since this sequence result was last shown, the " + ", ".join(changed) + " changed. All tables "
                   "below are recomputed with the current selection, so they may differ from the earlier result.")


def render_sequence_actions(configs, objects, window, supporting, pattern_label, matching, settings, extra, prefix):
    """Inspect matching trajectories (Visual Exploration) and Compare these configurations in PDP."""
    df = st.session_state.data
    signature = (clustering.data_fingerprint(df), tuple(map(str, configs)), tuple(map(str, objects)),
                 tuple(window)) + tuple(extra)
    handoff = navigation.make_handoff(f"Sequence Analysis ({prefix})", configs, objects, window, supporting,
                                      pattern_label, matching, settings, signature)
    for key, where in ((navigation.INSPECT_KEY, 'Visual Exploration'), (navigation.PDP_HANDOFF_KEY, 'PDP')):
        old = st.session_state.get(key)
        if old and old['source'] == handoff['source'] and old['signature'] != signature:
            st.caption(f"The trajectories last sent to {where} came from earlier settings; send them again to update.")
    a1, a2 = st.columns(2)
    a1.button("Inspect matching trajectories", key=f"{prefix}_inspect", disabled=not supporting,
              on_click=navigation.go_inspect, args=(handoff,),
              help="Opens Visual Exploration with these trajectories highlighted among all analysed ones, in the "
                   "sequence time window.")
    a2.button("Compare these configurations in PDP", key=f"{prefix}_to_pdp", disabled=not supporting,
              on_click=navigation.go_pdp, args=(handoff,),
              help="Opens PDP with the supporting configurations and the sequence time window. PDP shows which "
                   "objects it will use before you compute.")


def render_custom_encoding(df, configs, objects, window, compress):
    """One step feature, ordered cut-offs and token labels; search the resulting token sequences."""
    st.caption("Experimental. Choose a step feature, cut-offs and one token label per interval. A value equal to a "
               "cut-off gets the higher token, as with the 2 m L/H preset (cut-off 2, labels L H). The L/H view "
               "above is not affected.")
    c1, c2, c3 = st.columns(3)
    feature = c1.selectbox("Feature", list(sequence_analysis.CUSTOM_FEATURES), key="seq_custom_feature")
    cuts_text = c2.text_input("Cut-offs (increasing)", **widget_default("seq_custom_cuts", "2"),
                              key="seq_custom_cuts", help="For example 1, 3")
    labels_text = c3.text_input("Token labels (low to high)", **widget_default("seq_custom_labels", "L H"),
                                key="seq_custom_labels", help="One letter or digit per interval, e.g. S M F")
    try:
        cuts = sequence_analysis.parse_cutoffs(cuts_text)
        labels = sequence_analysis.parse_labels(labels_text, len(cuts) + 1)
    except ValueError as e:
        st.error(str(e))
        return
    if window is None:
        return
    unit = 'm' if feature.startswith('Step distance') else 'm per tst unit'
    bounds = [f"{labels[0]}: < {cuts[0]:g}"] + [f"{labels[i]}: {cuts[i-1]:g} to < {cuts[i]:g}"
                                                 for i in range(1, len(cuts))] + [f"{labels[-1]}: ≥ {cuts[-1]:g}"]
    st.caption(f"Intervals ({unit}): " + " · ".join(bounds) + f" · {'run-length compressed' if compress else 'no compression'} "
               "(compression follows the L/H setting above)")
    steps = sequence_analysis.step_table(df, configs, objects, *window)
    if steps.empty:
        return
    steps, seqs = sequence_analysis.custom_step_sequences(steps, feature, cuts, labels, compress)
    st.dataframe(seqs, use_container_width=True, hide_index=True)
    p1, p2 = st.columns(2)
    pattern = sequence_analysis.parse_pattern(
        p1.text_input("Search pattern", **widget_default("seq_custom_pattern", ' '.join(labels[:2])),
                      key="seq_custom_pattern", help="Tokens in order, e.g. " + ' '.join(labels[:2])))
    mode = p2.radio("Matching", ["Ordered, gaps allowed", "Token co-occurrence (order ignored)"], key="seq_custom_mode")
    unknown = [t for t in pattern if t not in labels]
    if unknown:
        st.warning("Not a token of this encoding: " + ", ".join(unknown))
    seq_map = dict(zip(seqs['Trajectory'], seqs['Sequence']))
    supporting, k, n, freq = sequence_analysis.pattern_support(seq_map, pattern, mode.startswith("Ordered"))
    if pattern:
        st.metric("Custom pattern frequency", f"{k}/{n} = {freq:.3f}")
        st.write("Supporting: " + (", ".join(supporting) if supporting else "none"))
        settings = f"custom {feature}, cut-offs {', '.join(f'{c:g}' for c in cuts)}, labels {''.join(labels)}"
        render_sequence_actions(configs, objects, window, supporting, ' '.join(pattern), mode, settings,
                                (feature, tuple(cuts), tuple(labels), compress, ' '.join(pattern), mode), "custom")
    tag = f"{'dist' if unit == 'm' else 'speed'}_cuts{'-'.join(f'{c:g}' for c in cuts)}_{''.join(labels)}"
    st.download_button("Download custom sequences (CSV)", seqs.to_csv(index=False, float_format='%.17g'),
                       f"custom_sequences_{tag}.csv", "text/csv", key="dl_custom_sequences")


def render_inspect_panel(df):
    """Visual Exploration: the trajectories handed over by Sequence Analysis, highlighted among the population."""
    h = st.session_state.get(navigation.INSPECT_KEY)
    if not h:
        return
    st.subheader("Inspecting matching trajectories")
    st.info(f"From {h['source']}: {len(h['supporting'])} trajectories match **{h['pattern']}** ({h['matching']}). "
            f"Time window tst {h['window'][0]:g} to {h['window'][1]:g}; analysis population: "
            f"{len(h['population_configs'])} configurations × objects {', '.join(map(str, h['population_objects']))}. "
            f"Settings: {h['settings']}.")
    note = navigation.population_note(h, st.session_state.shared_selected_configs,
                                      st.session_state.shared_selected_objects)
    if note:
        st.warning(note)
    fig = navigation.inspect_figure(create_pitch_figure(st.session_state.court_type), df, h)
    render_interactive_chart(fig, key="inspect_matching_chart")
    st.caption("Supporting: " + ", ".join(h['supporting']))
    b1, b2 = st.columns(2)
    b1.button("Back to the sequence result", key="inspect_back", on_click=navigation.go_back_to_sequences,
              type="primary")
    b2.button("Stop inspecting", key="inspect_stop", on_click=navigation.clear, args=(navigation.INSPECT_KEY,))
    st.markdown("---")


def pdp_handoff_configs(selected_configs, selected_objects):
    """PDP: apply a Sequence Analysis hand-off (supporting configurations) and say which objects PDP will use."""
    h = st.session_state.get(navigation.PDP_HANDOFF_KEY)
    if not h:
        return selected_configs
    configs = [c for c in h['supporting_configs'] if c in st.session_state.get('config_sources', h['supporting_configs'])]
    st.info(f"**Comparing configurations from {h['source']}** (pattern {h['pattern']}, {h['matching']}): "
            f"{', '.join(configs)}. Time window carried over: tst {h['window'][0]:g} to {h['window'][1]:g}. "
            f"**PDP will use objects {', '.join(map(str, selected_objects)) or '(none selected)'}** "
            "(the sidebar objects) for these configurations. Nothing is computed until you start PDP.")
    note = navigation.population_note(h, st.session_state.shared_selected_configs, selected_objects)
    if note and 'objects' in note:
        st.warning("The sidebar objects changed after this hand-off: PDP uses the objects listed above.")
    b1, b2 = st.columns(2)
    b1.button("Back to the sequence result", key="pdp_handoff_back", on_click=navigation.go_back_to_sequences)
    b2.button("Use the sidebar configurations instead", key="pdp_handoff_clear", on_click=navigation.clear,
              args=(navigation.PDP_HANDOFF_KEY,))
    return configs


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def persisted_setting_validators(config_sources, objects, time_range=None):
    """Checks for restored settings: return a valid value, or None to keep the default."""
    def subset(options):
        return lambda v: [o for o in options if o in v] if isinstance(v, list) and any(o in v for o in options) else None
    def choice(options):
        return lambda v: v if v in options else None
    def in_time_range(v):
        if not _is_number(v) or time_range is None:
            return None
        return float(v) if time_range[0] <= v <= time_range[1] else None
    return {
        'court_type': choice(COURT_OPTIONS),
        'show_court_background': lambda v: v if isinstance(v, bool) else None,
        'sidebar_configs': subset(config_sources),
        'sidebar_objects': subset(objects),
        'analysis_method': choice(ANALYSIS_METHODS),
        'visual_start': in_time_range,
        'visual_end': in_time_range,
        'visual_agg_type': choice(["none", "mean", "median"]),
        'visual_temp_res': lambda v: float(v) if _is_number(v) and v >= 0.1 else None,
        'anim_speed': lambda v: int(v) if _is_number(v) and v == int(v) and 50 <= v <= 1000 and v % 50 == 0 else None,
        'anim_smooth': lambda v: v if isinstance(v, bool) else None,
        'anim_interp_steps': lambda v: int(v) if _is_number(v) and v == int(v) and 2 <= v <= 20 else None,
        'pdp_reference_system': choice(list(pdp_reference_systems.SYSTEMS)),
        'pdp_c4_estimator': choice(list(pdp_reference_systems.ESTIMATORS)),
    }


def export_settings_json(df):
    """The current settings as portable JSON (no data, only the choices that shape the views)."""
    settings = browser_storage.current_settings(PERSISTED_SETTINGS)
    payload = {
        'format': SETTINGS_FORMAT,
        'version': SETTINGS_VERSION,
        'dataset_files': st.session_state.get('filename'),   # for reference only, not checked
        'settings': {k: settings[k] for k in PERSISTED_SETTINGS if k in settings},
    }
    return json.dumps(payload, indent=2)


def parse_settings_import(text, df):
    """
    Validate pasted settings against the loaded dataset.
    Returns (settings, errors); settings is only usable when errors is empty.
    """
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as e:
        return None, [f"This is not valid JSON ({e})."]
    if not isinstance(payload, dict) or payload.get('format') != SETTINGS_FORMAT:
        return None, ["This is not a SAMTool settings text (the field \"format\": \"samtool-settings\" is missing)."]
    version = payload.get('version')
    if not isinstance(version, int) or version > SETTINGS_VERSION:
        return None, [f"Unsupported settings version {version!r}; this tool reads version {SETTINGS_VERSION}."]
    settings = payload.get('settings')
    if not isinstance(settings, dict) or not settings:
        return None, ["The required field \"settings\" is missing or empty."]

    config_sources = sorted(df['config_source'].drop_duplicates().tolist(), key=config_sort_key)
    objects = sorted(df['obj'].unique())
    time_range = (float(df['tst'].min()), float(df['tst'].max()))
    validators = persisted_setting_validators(config_sources, objects, time_range)
    errors, cleaned = [], {}
    unknown = [k for k in settings if k not in validators]
    if unknown:
        errors.append("Unknown settings: " + ", ".join(unknown) + ".")
    for key, value in settings.items():
        if key not in validators:
            continue
        if key in ('sidebar_configs', 'sidebar_objects'):
            options = config_sources if key == 'sidebar_configs' else objects
            if not isinstance(value, list) or not value:
                errors.append(f"\"{key}\" must be a non-empty list.")
                continue
            missing = [v for v in value if v not in options]
            if missing:
                what = 'Configurations' if key == 'sidebar_configs' else 'Objects'
                errors.append(f"{what} not in the loaded dataset: " + ", ".join(map(str, missing)) + ".")
                continue
        result = validators[key](value)
        if result is None:
            hint = f" (allowed: {time_range[0]:g} to {time_range[1]:g})" if key in ('visual_start', 'visual_end') else ""
            errors.append(f"Unsupported value for \"{key}\": {value!r}{hint}.")
        else:
            cleaned[key] = result
    if 'visual_start' in cleaned and 'visual_end' in cleaned and cleaned['visual_start'] > cleaned['visual_end']:
        errors.append("\"visual_start\" is after \"visual_end\".")
    return cleaned, errors
from ui_components import configuration_selector

# Common Plotly configuration for interactive charts
PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "doubleClick": "reset",
    "modeBarButtonsToAdd": [
        "zoom2d",
        "pan2d",
        "autoScale2d",
        "resetScale2d"
    ],
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d"
    ]
}


def reconcile_pdp_choices(config_ids):
    """
    Keep the user's chosen cluster count, similarity target and K across reruns in which their
    widgets are hidden (Streamlit drops hidden widget values) and across recomputations, and adjust
    them visibly when a changed configuration selection makes them invalid.
    Returns the chosen cluster count (always valid for config_ids) and messages to show.
    """
    s = st.session_state
    notes = []
    n_configs = len(config_ids)
    max_clusters = min(10, n_configs)
    chosen = s.get('pdp_n_clusters', s.get('pdp_chosen_n_clusters'))
    if chosen is None:
        chosen = s.get('pdp_optimal_n') or 2
    if n_configs >= 2:
        valid = min(max(2, int(chosen)), max_clusters)
        if valid != chosen:
            notes.append(f"Number of clusters adjusted from {chosen} to {valid}: only {n_configs} configurations are selected.")
        chosen = valid
    else:
        chosen = n_configs
    s.pdp_chosen_n_clusters = chosen
    if max_clusters > 2:
        s.pdp_n_clusters = chosen          # restore the slider (before it is created)

    target = s.get('pdp_target_config', s.get('pdp_chosen_target'))
    if target is not None and target not in config_ids and config_ids:
        notes.append(f"Similarity query reset: {target} is no longer selected; showing {config_ids[0]}.")
        target = config_ids[0]
    if target is not None:
        s.pdp_chosen_target = target
        s.pdp_target_config = target

    max_k = n_configs - 1
    k = s.get('pdp_k_similar', s.get('pdp_chosen_k'))
    if k is not None and max_k > 1:
        valid_k = min(max(1, int(k)), max_k)
        if valid_k != k:
            notes.append(f"Number of similar configurations (K) adjusted from {k} to {valid_k}: "
                         f"only {max_k} other configurations are selected.")
        s.pdp_chosen_k = valid_k
        s.pdp_k_similar = valid_k
    return chosen, notes


def pdp_partition(variant_key, n_clusters):
    """
    Cluster labels for one computed variant with the chosen count, always from that variant's own
    distance matrix and configuration order (shared average-linkage hierarchy). Cached per run.
    """
    s = st.session_state
    cache_key = (s.get('pdp_run_signature'), variant_key, n_clusters, tuple(s.pdp_config_ids))
    cache = s.setdefault('_pdp_partition_cache', {})
    if cache_key not in cache:
        if len(cache) > 32:
            cache.clear()
        if len(s.pdp_config_ids) < 2:
            labels = np.zeros(len(s.pdp_config_ids), dtype=int)
        else:
            labels, _ = pdp_analysis.perform_hierarchical_clustering(s.pdp_results_all[variant_key], n_clusters)
        cache[cache_key] = labels
    return cache[cache_key]


def pdp_norm_kwargs(variant_key):
    """Normalisation context of the completed run (stored at compute time, not pending widgets)."""
    s = st.session_state
    return dict(n_objects=s.get('pdp_norm_n_objects'),
                window_length=s.get('pdp_norm_window_length'),
                n_windows=s.get('pdp_norm_n_windows'),
                buffer_factor=pdp_analysis.pdp_buffer_factor(
                    variant_key, *s.get('pdp_norm_buffers', (s.get('pdp_norm_buffer_x', 0), s.get('pdp_norm_buffer_y', 0)))),
                n_external_points=s.get('pdp_norm_n_external_points', 0),
                n_descriptors=s.get('pdp_norm_n_descriptors', 2))


def pdp_max_distance(variant_key):
    """Analytical maximum raw distance for one variant of the completed run (None if unknown)."""
    return pdp_analysis.pdp_max_possible_distance(**pdp_norm_kwargs(variant_key))


def pdp_pair_rows(config_ids, distance_matrix, max_possible, configs):
    """Pairwise table rows: raw distance, normalised distance and its complement (same run and variant)."""
    rows = []
    for a in range(len(configs)):
        for b in range(a + 1, len(configs)):
            raw = distance_matrix[list(config_ids).index(configs[a]), list(config_ids).index(configs[b])]
            normalised = pdp_analysis.normalised_pdp_percent(raw, max_possible)
            row = {'Config A': configs[a], 'Config B': configs[b], 'Raw PDP distance': f"{raw:g}"}
            if normalised is not None:
                row['Normalised distance (%)'] = f"{normalised:.2f}%"
                row['Similarity complement (100 − %)'] = f"{100 - normalised:.2f}%"
            rows.append(row)
    return rows


PDP_VARIANT_NAMES = {"fundamental": "Fundamental", "buffer": "Buffer", "rough": "Rough",
                     "buffer_rough": "Buffer + Rough"}


class PdpProgress:
    """
    Progress of the configuration pairs actually calculated, one bar per variant (inside st.status).

    The bar moves only when a pair is finished, and the page is updated at most every
    MIN_INTERVAL seconds so reporting does not slow the calculation. The cached calculation calls
    back only when it runs, so a variant without any callback was not recalculated: its stored
    result for identical settings and data was returned.
    """
    MIN_INTERVAL = 0.25

    def __init__(self, variant_keys):
        self.variant_keys = list(variant_keys)
        self.started = time.perf_counter()
        self.lines = []
        self.current = None

    def start(self, variant_key):
        self._close_variant()
        self.current, self.pairs = variant_key, None
        self.variant_started, self.last_update = time.perf_counter(), 0.0
        position = (f" (variant {self.variant_keys.index(variant_key) + 1} of {len(self.variant_keys)})"
                    if variant_key in self.variant_keys and len(self.variant_keys) > 1 else "")
        self.label = PDP_VARIANT_NAMES.get(variant_key, variant_key) + position
        self.bar = st.progress(0.0, text=f"{self.label}: preparing data")

    def __call__(self, completed, total):
        self.pairs = (completed, total)
        now = time.perf_counter()
        if completed == total or now - self.last_update >= self.MIN_INTERVAL:
            self.last_update = now
            self.bar.progress(completed / total,
                              text=f"{self.label}: {completed:,} of {total:,} configuration pairs calculated "
                                   f"· {now - self.started:.0f} s elapsed")

    def _close_variant(self):
        if self.current is None:
            return
        name = PDP_VARIANT_NAMES.get(self.current, self.current)
        if self.pairs is None:
            text = f"{name}: stored results for identical settings and data reused (no pairs recalculated)"
        else:
            text = (f"{name}: {self.pairs[1]:,} configuration pairs calculated in "
                    f"{time.perf_counter() - self.variant_started:.1f} s")
        self.bar.progress(1.0, text=text)
        self.lines.append(text)
        self.current = None

    def finish(self):
        self._close_variant()
        return self.lines


def pdp_settings_text(n_configs, objects, start, end, window, variant_keys, buffer_xy, rough_xy, n_external):
    """Run settings for messages (no credentials or other session contents)."""
    return (f"{n_configs} configurations, objects {', '.join(map(str, objects))}, "
            f"time {start:g}–{end:g}, window {window}, "
            f"variants {', '.join(PDP_VARIANT_NAMES.get(k, k) for k in variant_keys)}, "
            f"Buffer X/Y {buffer_xy[0]:g}/{buffer_xy[1]:g} m, Rough X/Y {rough_xy[0]:g}/{rough_xy[1]:g} m, "
            f"external points {n_external}")


def pdp_settings_record(df, configs, objects, start, end, window, variant_keys,
                        buffer_xy, rough_xy, external_points):
    """
    Settings of a PDP computation, as shown to the user (pending or completed). Buffer and Rough
    values are kept only when a selected variant uses them.
    """
    mask = df['config_source'].isin(configs) & df['obj'].isin(objects)
    all_times = np.sort(df.loc[mask, 'tst'].unique())
    used = all_times[(all_times >= start) & (all_times <= end)]
    uses_buffer = any(k in pdp_analysis.BUFFER_VARIANTS for k in variant_keys)
    uses_rough = any(k in pdp_analysis.ROUGH_VARIANTS for k in variant_keys)
    reference = pdp_reference_ui.current_reference_record()
    if reference.get('system', 'G2') != 'G2':      # R/C: Buffer and Rough per descriptor, not X/Y
        buffer_xy, rough_xy = reference.get('descriptor_buffer'), reference.get('descriptor_rough')
    return {
        'filename': st.session_state.get('filename') or 'unknown file',
        'configs': list(configs), 'objects': list(objects),
        'start': start, 'end': end, 'n_steps': len(used),
        # Position of the first and last used time step among all time steps of the selected data
        'first_index': int(np.searchsorted(all_times, used[0])) if len(used) else None,
        'last_index': int(np.searchsorted(all_times, used[-1])) if len(used) else None,
        'window': window, 'n_windows': max(0, len(used) - window + 1),
        'variants': list(variant_keys),
        'buffer': (dict(buffer_xy) if isinstance(buffer_xy, dict) else tuple(buffer_xy)) if uses_buffer else None,
        'rough': (dict(rough_xy) if isinstance(rough_xy, dict) else tuple(rough_xy)) if uses_rough else None,
        'external': [tuple(p) for p in external_points or ()],
        'external_switch': bool(st.session_state.get('pdp_use_external', False)),
        'reference': reference,
    }


def pdp_run_params(variant_key):
    """Buffer/Rough values the completed result of one variant actually used."""
    run = st.session_state.get('pdp_run_settings') or {}
    xy = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (0, 0)   # R/C runs store per-descriptor dicts
    return pdp_analysis.pdp_variant_parameters(variant_key, *xy(run.get('buffer')), *xy(run.get('rough')))


def _parameter_text(values, name):
    """'Buffer X/Y 1/1 m' (G2) or 'Buffer per descriptor: cyclist_road_along 1, ... m' (R/C)."""
    if isinstance(values, dict):
        return f"{name} per descriptor: " + ", ".join(f"{d} {v:g}" for d, v in values.items()) + " m"
    return f"{name} X/Y {values[0]:g}/{values[1]:g} m"


def pdp_run_external():
    """External points the completed results used ([] when they were off)."""
    return list((st.session_state.get('pdp_run_settings') or {}).get('external', []))


def pdp_variant_caption(variant_key):
    """One line for a result view: its variant and the completed-run settings that shaped it."""
    run = st.session_state.get('pdp_run_settings')
    if not run:
        return f"{PDP_VARIANT_NAMES.get(variant_key, variant_key)} result"
    buffer = (_parameter_text(run.get('buffer') or (0, 0), "Buffer") if variant_key in pdp_analysis.BUFFER_VARIANTS
              else "no Buffer")
    rough = (_parameter_text(run.get('rough') or (0, 0), "Rough") if variant_key in pdp_analysis.ROUGH_VARIANTS
             else "no Rough")
    external = f"{len(run['external'])} external point(s)" if run['external'] else "external points off"
    return (f"**{PDP_VARIANT_NAMES.get(variant_key, variant_key)} result** · "
            f"reference system {(run.get('reference') or {}).get('label', 'G2')} · {buffer} · {rough} · "
            f"window {run['window']} ({run['n_windows']} window{'s' if run['n_windows'] != 1 else ''}) · {external}")


def show_pdp_settings(run, entered_buffer=None, entered_rough=None):
    """Compact settings summary. entered_*: field values, to say when they are not used."""
    configs = run['configs']
    names = ", ".join(str(c).replace('Config_', '') for c in configs)
    index_note = (f", time-step positions {run['first_index']}–{run['last_index']} of the selected data"
                  if run['first_index'] is not None and
                  (run['first_index'], run['last_index']) != (run['start'], run['end']) else "")

    def used(values, variant_names, entered):
        if isinstance(values, dict):
            return (", ".join(f"{d} {v:g}" for d, v in values.items()) + f" m (per descriptor; used by {variant_names})")
        if values is not None:
            return f"X/Y {values[0]:g}/{values[1]:g} m (used by {variant_names})"
        if entered is not None and any(entered):
            return (f"not used: entered X/Y {entered[0]:g}/{entered[1]:g} m apply only if you select "
                    f"{variant_names}")
        return "not used"

    lines = [
        f"**Data:** {run['filename']} · {len(configs)} configurations"
        + (f" ({names})" if len(configs) <= 12 else "") + f" · objects {', '.join(map(str, run['objects']))}",
        f"**Time:** tst {run['start']:g} to {run['end']:g} ({run['n_steps']} time steps{index_note}). "
        "tst is the time index in the file; its unit depends on the dataset.",
        f"**Window:** {run['window']} observations → {run['n_windows']} analysed "
        f"window{'s' if run['n_windows'] != 1 else ''}",
        f"**Reference system:** {pdp_reference_ui.reference_record_text(run.get('reference'))}",
        f"**Variants:** {', '.join(PDP_VARIANT_NAMES.get(k, k) for k in run['variants']) or 'none selected'}",
        f"**Buffer:** {used(run['buffer'], 'Buffer or Buffer + Rough', entered_buffer)}",
        f"**Rough:** {used(run['rough'], 'Rough or Buffer + Rough', entered_rough)}",
        "**External points:** " + ("ON: " + "; ".join(f"#{i + 1} {n} ({x:.10g}, {y:.10g})"
                                                      for i, (n, x, y) in enumerate(run['external']))
                                   if run['external'] else
                                   "ON, but no points chosen: nothing is added" if run.get('external_switch')
                                   else "OFF"),
    ]
    st.markdown("  \n".join(lines))
    if len(configs) > 12:
        with st.expander(f"Show all {len(configs)} configuration IDs"):
            st.write(names)


def show_observation_lookup(df):
    """
    Read the X/Y of one measured observation (configuration, object, timestamp) and, on request, copy
    them unrounded into the external-point fields. Uses its own selections, so the analysis selection is
    unchanged, and adds nothing by itself: the point stays static wherever the object moves.
    """
    def keep_valid(key, options):
        if key in st.session_state and st.session_state[key] not in options:
            del st.session_state[key]          # e.g. after loading another dataset

    configs = sorted(df['config_source'].unique(), key=config_sort_key)
    keep_valid('pdp_src_config', configs)
    src_config = st.selectbox("Configuration", configs, key='pdp_src_config')
    in_config = df[df['config_source'] == src_config]
    objects = sorted(in_config['obj'].unique())
    keep_valid('pdp_src_obj', objects)
    src_obj = st.selectbox("Object", objects, key='pdp_src_obj')
    rows = in_config[in_config['obj'] == src_obj].sort_values('tst')
    times = list(rows['tst'].unique())
    keep_valid('pdp_src_tst', times)
    src_tst = st.selectbox("Measured timestamp (tst)", times, key='pdp_src_tst', format_func=lambda t: f"{t:g}")
    row = rows[rows['tst'] == src_tst].iloc[0]
    x, y = float(row['x']), float(row['y'])
    st.markdown(f"Observed position: **X = {x!r}**, **Y = {y!r}**")

    def use_coordinates():
        st.session_state.pdp_custom_x, st.session_state.pdp_custom_y = x, y
        if not st.session_state.get('pdp_custom_name'):
            st.session_state.pdp_custom_name = f"{src_config} obj {src_obj} tst {src_tst:g}"

    st.button("Use these coordinates in the fields below", key='pdp_src_use', on_click=use_coordinates)
    st.caption("This only fills the X/Y fields (and an empty name) as a starting point. Edit them if needed, "
               "then click **Add Custom Point**. The point stays fixed; it does not follow the object.")


def show_pdp_failure(failure):
    """A failed PDP calculation: stage, explanation, settings, next action and collapsed details."""
    if failure['error_type'] == 'MemoryError':
        explanation = "The calculation needed more memory than is available."
    else:
        explanation = "The calculation stopped because of an unexpected error."
    completed = (f"Completed before the failure: {', '.join(failure['completed'])}. "
                 if failure['completed'] else "")
    st.error(f"**PDP calculation failed during: {failure['stage']}.** {explanation}\n\n"
             f"**Settings:** {failure['settings']}\n\n"
             f"{completed}No results were stored for this request, so no results are shown for these settings. "
             "Try fewer configurations, a shorter time range, a smaller window or fewer variants, "
             "then click **Compute PDP Analysis** again.")
    with st.expander("Technical details"):
        st.code(failure['details'])


def pdp_result_settings_text():
    """Settings behind the stored PDP results (for view messages)."""
    s = st.session_state
    return (f"{len(s.get('pdp_config_ids') or [])} configurations, {s.get('pdp_norm_n_objects')} objects, "
            f"window {s.get('pdp_norm_window_length')}, "
            f"variants {', '.join(PDP_VARIANT_NAMES.get(k, k) for k in (s.get('pdp_results_all') or {}))}")


@contextmanager
def pdp_view_guard(view, next_action="Try opening this view again, or select fewer configurations or windows."):
    """
    Build one PDP result view; if it fails, say so without discarding the computed distances.
    Streamlit's stop/rerun signals are not Exceptions and pass through unchanged.
    """
    try:
        yield
    except Exception:
        st.warning(f"**Could not build the {view}.** The PDP distance results are not affected and remain "
                   f"valid for the current settings ({pdp_result_settings_text()}). {next_action}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


PDP_ADVANCED_SECTIONS_NOTE = (
    "**Parameter Impact Analysis, Configuration Similarity Explorer and Cluster Quality Metrics** appear "
    "below the results once **Compute PDP Analysis** has finished for the current settings. With detailed "
    "data, start with a few configurations or a shorter time range so the run finishes quickly.")


PDP_COMPLEMENT_NOTE = ("Normalised distance = raw distance ÷ analytical maximum for this run and variant × 100. "
                       "The similarity complement is 100 minus that percentage: a rescaled distance, not a "
                       "probability, a safety score or proof that two encounters behave the same.")


def show_point_lookup(fig):
    """For dense PDP matrices (hover shows row/column indices): index-to-point tables."""
    tables = pdp_analysis.point_lookup_tables(fig)
    if tables:
        with st.expander("Point index lookup (large matrices show indices in hover)"):
            for panels, table in tables.items():
                st.caption(panels)
                st.dataframe(table, hide_index=True, height=240, use_container_width=True)

def render_interactive_chart(fig, caption=None, key=None, use_container_width=True):
    """Render a Plotly figure with consistent interactive controls."""
    if fig.layout.uirevision == 'plain-coordinates':
        use_container_width = True
    if not use_container_width:
        # Center the chart using columns when fixed width is used
        # Using [1, 2, 1] ratio to center the 500px chart
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.plotly_chart(fig, use_container_width=False, config=PLOTLY_CONFIG, key=key)
            if caption:
                st.caption(caption)
    else:
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG, key=key)
        if caption:
            st.caption(caption)

# Page configuration
st.set_page_config(
    page_title="Spatiotemporal Analysis and Modelling",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS to prevent scroll jumping
st.markdown("""
    <style>
    /* Prevent auto-scroll during updates */
    .main {
        scroll-behavior: auto;
    }
    </style>
""", unsafe_allow_html=True)

# Password protection
def check_password():
    """Returns `True` if the user had the correct password."""
    
    def password_entered():
        """Checks whether a password entered by the user is correct."""
        if st.session_state.get("password") == "GIST":
            st.session_state["password_correct"] = True
            st.session_state.pop("password", None)
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        # First run, show input for password.
        st.title("Spatiotemporal Analysis and Modelling")
        st.text_input(
            "Password", type="password", on_change=password_entered, key="password"
        )
        st.info("Please enter the password provided by your instructor.")
        return False
    elif not st.session_state["password_correct"]:
        # Password not correct, show input + error.
        st.title("Spatiotemporal Analysis and Modelling")
        st.text_input(
            "Password", type="password", on_change=password_entered, key="password"
        )
        st.error("Incorrect password. Please try again.")
        return False
    else:
        # Password correct.
        return True

if not check_password():
    st.stop()  # Do not continue if check_password is not True.

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'current_time' not in st.session_state:
    st.session_state.current_time = 0
if 'is_playing' not in st.session_state:
    st.session_state.is_playing = False
if 'max_time' not in st.session_state:
    st.session_state.max_time = 0
if 'filename' not in st.session_state:
    st.session_state.filename = None
if 'court_type' not in st.session_state:
    st.session_state.court_type = 'No selection'
if 'uploaded_filenames' not in st.session_state:
    st.session_state.uploaded_filenames = []
if 'config_sources' not in st.session_state:
    st.session_state.config_sources = []
# Initialize shared selection state (used by centralized selection panel)
if 'shared_selected_configs' not in st.session_state:
    st.session_state.shared_selected_configs = []
if 'shared_selected_objects' not in st.session_state:
    st.session_state.shared_selected_objects = []
# Initialize widget keys (avoids flicker when using default parameter)
if 'sidebar_configs' not in st.session_state:
    st.session_state.sidebar_configs = []
if 'sidebar_objects' not in st.session_state:
    st.session_state.sidebar_objects = []
# Flag to track if initial widget sync has been done (prevents first-interaction flicker)
if 'widgets_synced' not in st.session_state:
    st.session_state.widgets_synced = False

# ============================================================================
# NOTE: Utility functions (get_color, douglas_peucker, load_data, etc.)
# are now imported from modules/utils.py
# ============================================================================

# ============================================================================
# NOTE: Clustering functions (format_features_dataframe, extract_trajectory_features, etc.)
# are now imported from modules/clustering.py
# ============================================================================

# ============================================================================
# NOTE: Sequence analysis functions (create_spatial_grid, build_*_sequence, etc.)
# are now imported from modules/sequence_analysis.py
# ============================================================================

# Draw soccer pitch
def create_football_pitch():
    """Create a Plotly figure with soccer pitch markings"""
    fig = go.Figure()
    
    # Field dimensions
    pitch_width = 110
    pitch_height = 72
    
    # Field boundary
    fig.add_shape(type="rect", x0=0, y0=0, x1=pitch_width, y1=pitch_height,
                  line=dict(color="green", width=2))
    
    # Center line
    fig.add_shape(type="line", x0=pitch_width/2, y0=0, 
                  x1=pitch_width/2, y1=pitch_height,
                  line=dict(color="green", width=2))
    
    # Center circle
    fig.add_shape(type="circle", 
                  xref="x", yref="y",
                  x0=pitch_width/2 - 9.15, y0=pitch_height/2 - 9.15,
                  x1=pitch_width/2 + 9.15, y1=pitch_height/2 + 9.15,
                  line=dict(color="green", width=2))
    
    # Penalty areas
    # Left penalty area
    fig.add_shape(type="rect", x0=0, y0=pitch_height/2 - 20.15,
                  x1=16.5, y1=pitch_height/2 + 20.15,
                  line=dict(color="green", width=2))
    # Right penalty area
    fig.add_shape(type="rect", x0=pitch_width - 16.5, y0=pitch_height/2 - 20.15,
                  x1=pitch_width, y1=pitch_height/2 + 20.15,
                  line=dict(color="green", width=2))
    
    # Goal areas
    # Left goal area
    fig.add_shape(type="rect", x0=0, y0=pitch_height/2 - 9,
                  x1=5.5, y1=pitch_height/2 + 9,
                  line=dict(color="green", width=2))
    # Right goal area
    fig.add_shape(type="rect", x0=pitch_width - 5.5, y0=pitch_height/2 - 9,
                  x1=pitch_width, y1=pitch_height/2 + 9,
                  line=dict(color="green", width=2))
    
    # Penalty spots
    fig.add_trace(go.Scatter(x=[11, pitch_width - 11], 
                             y=[pitch_height/2, pitch_height/2],
                             mode='markers', marker=dict(size=5, color='green'),
                             showlegend=False, hoverinfo='skip'))
    
    # Center spot
    fig.add_trace(go.Scatter(x=[pitch_width/2], y=[pitch_height/2],
                             mode='markers', marker=dict(size=5, color='green'),
                             showlegend=False, hoverinfo='skip'))
    
    fig.update_layout(
        width=900,
        height=600,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(
            range=[0, pitch_width],
            showgrid=False,
            zeroline=False,
            constrain='domain',
            fixedrange=False
        ),
        yaxis=dict(
            range=[0, pitch_height],
            showgrid=False,
            zeroline=False,
            scaleanchor='x',
            scaleratio=1,
            fixedrange=False
        ),
        plot_bgcolor='lightgreen',
        showlegend=True,
        hovermode='closest',
        dragmode='pan',
        uirevision='football-pitch'
    )
    
    return fig

# Draw tennis court
def create_tennis_court():
    """Create a Plotly figure with tennis court markings"""
    fig = go.Figure()
    
    # Court dimensions (in meters)
    court_width = 8.23  # Singles court width
    court_length = 23.77
    
    # Doubles court dimensions
    doubles_width = 10.97
    doubles_alley_width = (doubles_width - court_width) / 2  # 1.37m on each side
    
    # Service box and other measurements
    service_line_distance = 6.40  # Distance from net to service line
    center_service_line_start = 11.88  # Distance from baseline
    net_position = court_length / 2  # 11.885m
    
    # Origin is at bottom-left of SINGLES court
    # Doubles alleys extend into negative x (left) and beyond court_width (right)
    
    # Outer boundary (doubles court) - extends from -1.37 to 10.97-1.37=9.60
    fig.add_shape(type="rect", 
                  x0=-doubles_alley_width, y0=0, 
                  x1=court_width + doubles_alley_width, y1=court_length,
                  line=dict(color="white", width=3))
    
    # Singles sidelines (at x=0 and x=8.23)
    fig.add_shape(type="line", x0=0, y0=0, x1=0, y1=court_length,
                  line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=court_width, y0=0, x1=court_width, y1=court_length,
                  line=dict(color="white", width=2))
    
    # Baselines (full width including doubles alleys)
    fig.add_shape(type="line", 
                  x0=-doubles_alley_width, y0=0, 
                  x1=court_width + doubles_alley_width, y1=0,
                  line=dict(color="white", width=3))
    fig.add_shape(type="line", 
                  x0=-doubles_alley_width, y0=court_length, 
                  x1=court_width + doubles_alley_width, y1=court_length,
                  line=dict(color="white", width=3))
    
    # Net (center line) - full width including doubles alleys
    fig.add_shape(type="line", 
                  x0=-doubles_alley_width, y0=net_position, 
                  x1=court_width + doubles_alley_width, y1=net_position,
                  line=dict(color="white", width=2))
    
    # Service lines (6.40m from net on each side) - only within singles court
    service_line_bottom = net_position - service_line_distance
    service_line_top = net_position + service_line_distance
    
    fig.add_shape(type="line", x0=0, y0=service_line_bottom, 
                  x1=court_width, y1=service_line_bottom,
                  line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=0, y0=service_line_top, 
                  x1=court_width, y1=service_line_top,
                  line=dict(color="white", width=2))
    
    # Center service line (divides service boxes) - center of singles court
    center_x = court_width / 2  # 4.115m
    fig.add_shape(type="line", x0=center_x, y0=service_line_bottom, 
                  x1=center_x, y1=service_line_top,
                  line=dict(color="white", width=2))
    
    # Center mark on baselines (small marks)
    center_mark_length = 0.10  # 10cm
    fig.add_shape(type="line", x0=center_x, y0=0, 
                  x1=center_x, y1=center_mark_length,
                  line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=center_x, y0=court_length - center_mark_length, 
                  x1=center_x, y1=court_length,
                  line=dict(color="white", width=2))
    
    # Net posts (singles) - at edges of singles court
    post_diameter = 0.15
    fig.add_trace(go.Scatter(x=[0, court_width], 
                             y=[net_position, net_position],
                             mode='markers', 
                             marker=dict(size=8, color='white', symbol='square'),
                             showlegend=False, hoverinfo='skip'))
    
    # Add margin around court for player movement
    x_margin = 3.0  # 3 meters on each side
    y_margin = 4.0  # 4 meters behind each baseline 
    
    fig.update_layout(
        width=500,
        height=900,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(
            range=[-doubles_alley_width - x_margin, court_width + doubles_alley_width + x_margin],
            showgrid=False,
            zeroline=False,
            title="Court Width (m)",
            constrain='domain',
            fixedrange=False,
            autorange=False
        ),
        yaxis=dict(
            range=[-y_margin, court_length + y_margin],
            showgrid=False,
            zeroline=False,
            title="Court Length (m)",
            scaleanchor="x",
            scaleratio=1,
            constrain='domain',
            fixedrange=False,
            autorange=False
        ),
        plot_bgcolor='#25D366',  # WhatsApp green for grass court
        showlegend=True,
        hovermode='closest',
        dragmode='pan',
        uirevision='tennis-court'
    )
    
    return fig

MAP_LABEL_COLOR = '#262730'   # dark text for maps, which always have a light (white/green) background

def apply_readable_map_labels(fig):
    """
    Give a map figure a white canvas with dark labels. Streamlit's chart theme otherwise uses
    light text in dark mode, which disappears against the maps' white or green backgrounds.
    """
    axis_style = dict(tickfont=dict(color=MAP_LABEL_COLOR), title_font=dict(color=MAP_LABEL_COLOR),
                      gridcolor='#e6e6e6', zerolinecolor='#cccccc', linecolor='#cccccc')
    fig.update_layout(paper_bgcolor='white', font=dict(color=MAP_LABEL_COLOR),
                      legend=dict(font=dict(color=MAP_LABEL_COLOR)))
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig

def fit_axes_to_data(fig, xs, ys):
    """
    Set the initial view (also what "Reset axes" returns to) to all plotted data plus the court,
    if one is drawn, so no trajectory starts outside the view.
    """
    xs = [v for v in xs if v is not None and np.isfinite(v)]
    ys = [v for v in ys if v is not None and np.isfinite(v)]
    if not xs or not ys:
        return fig
    x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
    if fig.layout.xaxis.range is not None:
        x_min, x_max = min(x_min, fig.layout.xaxis.range[0]), max(x_max, fig.layout.xaxis.range[1])
    if fig.layout.yaxis.range is not None:
        y_min, y_max = min(y_min, fig.layout.yaxis.range[0]), max(y_max, fig.layout.yaxis.range[1])
    x_margin = max(0.05 * (x_max - x_min), 0.5)
    y_margin = max(0.05 * (y_max - y_min), 0.5)
    fig.update_xaxes(range=[x_min - x_margin, x_max + x_margin], autorange=False)
    fig.update_yaxes(range=[y_min - y_margin, y_max + y_margin], autorange=False)
    return fig

# Unified function to create pitch based on court type
def create_pitch_figure(court_type='Football'):
    """Create a Plotly figure with pitch markings based on court type"""
    return apply_readable_map_labels(_create_pitch_figure(court_type))

def _create_pitch_figure(court_type):
    if court_type not in ('Tennis', 'Football') or not st.session_state.get('show_court_background', True):
        fig = go.Figure()
        fig.update_layout(
            template='plotly_white',
            height=550,
            xaxis=dict(title='x (m)', autorange=True),
            yaxis=dict(title='y (m)', autorange=True, scaleanchor='x', scaleratio=1),
            plot_bgcolor='white',
            paper_bgcolor='white',
            hovermode='closest',
            dragmode='pan',
            uirevision='plain-coordinates'
        )
        return fig
    if court_type == 'Tennis':
        return create_tennis_court()
    else:
        return create_football_pitch()

# Sort key for configuration names by their numeric parts, e.g. Config_2 before Config_10
def config_sort_key(config):
    parts = re.split(r'(\d+)', str(config))
    return [(0, int(p), '') if p.isdigit() else (1, 0, p) for p in parts]

# Format a raw timestamp value as given in the data (no unit assumed)
def format_tst(value):
    """Return 'TST <value>', e.g. 'TST 12' or 'TST 0.0417'"""
    return f"TST {value:g}"

# Get court dimensions based on type
def get_court_dimensions(court_type='Football'):
    """Return court dimensions based on type"""
    if court_type == 'Tennis':
        return {
            'width': 8.23,  # Singles court width (origin at singles court)
            'height': 23.77,  # Court length
            'aspect_width': 400,
            'aspect_height': 1100
        }
    else:  # Football
        return {
            'width': 110,
            'height': 72,
            'aspect_width': 900,
            'aspect_height': 600
        }

# Aggregate data based on method
def aggregate_points(points, aggregation_type, temporal_resolution):
    """Aggregate points based on selected method"""
    if aggregation_type == 'Skip frames':
        return [points[i] for i in range(0, len(points), temporal_resolution)]
    
    elif aggregation_type == 'Average locations':
        aggregated = []
        for i in range(0, len(points), temporal_resolution):
            subset = points[i:i + temporal_resolution]
            if subset:
                avg_point = {
                    'x': np.mean([p['x'] for p in subset]),
                    'y': np.mean([p['y'] for p in subset]),
                    'timestamp': subset[0]['timestamp']
                }
                aggregated.append(avg_point)
        return aggregated
    
    elif aggregation_type == 'Spatially generalise':
        return utils.douglas_peucker(points, temporal_resolution)
    
    elif aggregation_type == 'Spatiotemporal generalise':
        return utils.douglas_peucker_spatiotemporal(points, temporal_resolution)
    
    elif aggregation_type == 'Smoothing average':
        aggregated = []
        for i in range(len(points) - temporal_resolution + 1):
            subset = points[i:i + temporal_resolution]
            if subset:
                avg_point = {
                    'x': np.mean([p['x'] for p in subset]),
                    'y': np.mean([p['y'] for p in subset]),
                    'timestamp': subset[i]['timestamp']
                }
                aggregated.append(avg_point)
        return aggregated
    
    return points

def interpolate_points(points, interpolation_steps=5):
    """
    Interpolate points to create smooth continuous movement between timestamps.
    
    Args:
        points: List of dicts with 'x', 'y', 'timestamp' keys
        interpolation_steps: Number of intermediate points to create between each pair
    
    Returns:
        List of interpolated points with smooth transitions
    """
    if len(points) < 2 or interpolation_steps < 1:
        return points
    
    interpolated = []
    
    for i in range(len(points) - 1):
        current = points[i]
        next_point = points[i + 1]
        
        # Add the current point
        interpolated.append(current)
        
        # Create intermediate points
        for step in range(1, interpolation_steps):
            alpha = step / interpolation_steps
            interp_point = {
                'x': current['x'] + alpha * (next_point['x'] - current['x']),
                'y': current['y'] + alpha * (next_point['y'] - current['y']),
                'timestamp': current['timestamp'] + alpha * (next_point['timestamp'] - current['timestamp'])
            }
            interpolated.append(interp_point)
    
    # Add the last point
    interpolated.append(points[-1])
    
    return interpolated

# Visualize static trajectories
def visualize_static(df, selected_configs, selected_objects, start_time, end_time, 
                     aggregation_type, temporal_resolution, translate_to_center=False, court_type='Football'):
    """Create static trajectory visualisation
    
    Option A: Colour by Configuration, Style by Object
    - Colour (hue) = Configuration/Rally - same rally = same colour
    - Line Style = Object (solid, dash, dot, dashdot)
    - Marker Shape = Object (circle, square, diamond, triangle-up)
    
    This matches PDP/MDS analysis where configurations are compared.
    """
    fig = create_pitch_figure(court_type)
    court_dims = get_court_dimensions(court_type)
    
    center_x = court_dims['width'] / 2
    center_y = court_dims['height'] / 2
    
    # === OPTION A: Color by Configuration, Style by Object ===
    # Colorblind-friendly Okabe-Ito palette for CONFIGURATIONS
    # Order: Blue, Yellow, Sky Blue, Reddish Purple, Vermilion, Orange, Black
    config_palette = ['#0072B2', '#F0E442', '#56B4E9', '#CC79A7', '#D55E00', '#E69F00', '#000000']
    
    # Line styles for OBJECTS (distinguishable even in grayscale/colorblind)
    object_line_styles = ['solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot']
    
    # Marker shapes for OBJECTS (redundant encoding with line style)
    object_marker_shapes = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'x']
    
    # Build config -> color mapping (deterministic by config index in selection)
    config_color_map = {}
    for idx, config in enumerate(selected_configs):
        config_color_map[config] = config_palette[idx % len(config_palette)]
    
    # Build object -> style mapping (deterministic by object index in selection)
    object_style_map = {}
    for idx, obj_id in enumerate(selected_objects):
        object_style_map[obj_id] = {
            'line_style': object_line_styles[idx % len(object_line_styles)],
            'marker_shape': object_marker_shapes[idx % len(object_marker_shapes)]
        }

    for config in selected_configs:
        config_data = df[df['config_source'] == config]
        
        for obj_id in selected_objects:
            obj_data = config_data[config_data['obj'] == obj_id]
            obj_data = obj_data[(obj_data['tst'] >= start_time) & (obj_data['tst'] <= end_time)]
            obj_data = obj_data.sort_values('tst')
            
            if len(obj_data) == 0:
                continue
            
            # Convert to list of dicts
            points = obj_data[['x', 'y', 'tst']].rename(columns={'tst': 'timestamp'}).to_dict('records')
            
            # Translate to center if in 2SA mode
            if translate_to_center and points:
                start_point = points[0]
                delta_x = center_x - start_point['x']
                delta_y = center_y - start_point['y']
                points = [{'x': p['x'] + delta_x, 'y': p['y'] + delta_y, 
                          'timestamp': p['timestamp']} for p in points]
            
            # Apply aggregation
            points = aggregate_points(points, aggregation_type, temporal_resolution)
            
            if len(points) < 2:
                continue
            
            x_coords = [p['x'] for p in points]
            y_coords = [p['y'] for p in points]
            timestamps = [p['timestamp'] for p in points]
            
            # Option A: Color by Configuration, Style by Object
            color = config_color_map[config]
            line_style = object_style_map[obj_id]['line_style']
            marker_shape = object_style_map[obj_id]['marker_shape']
            
            # Create legend group name
            legend_group = f'{config} | Obj {obj_id}'
            
            # Prepare hover text
            # Line hover: Conf ID, Obj ID, Time period
            time_period = f"{format_tst(timestamps[0])} - {format_tst(timestamps[-1])}"
            line_hover_text = (
                f"<b>Config:</b> {config}<br>"
                f"<b>Object:</b> {obj_id}<br>"
                f"<b>Time Period:</b> {time_period}<br>"
                f"<extra></extra>" # Hide secondary box
            )
            
            # Point hover: Conf ID, Obj ID, Time stamp
            point_hover_template = (
                f"<b>Config:</b> {config}<br>"
                f"<b>Object:</b> {obj_id}<br>"
                f"<b>TST:</b> %{{customdata}}<br>"
                f"x: %{{x:.2f}}m<br>y: %{{y:.2f}}m"
                f"<extra></extra>"
            )

            # Draw trajectory line and markers
            # Option A: Color by Config, Line Style by Object
            # User request: "lines of the movements are a bit to fat. Make them 2/3 the weight." (3 -> 2)
            
            # Trace 1: Visible Line (Drawn first) - Color by Config, Style by Object
            fig.add_trace(go.Scatter(
                x=x_coords, y=y_coords,
                mode='lines',
                name=f'{config} - Obj {obj_id}',
                legendgroup=legend_group,
                line=dict(color=color, width=2, dash=line_style),
                hoverinfo='skip', # Let ghost line handle hover
                showlegend=True
            ))

            # Trace 2: Ghost Line (Drawn second, on top, for easier hovering)
            # Create a wider semi-transparent overlay line to capture hover events
            # Using very low but non-zero opacity to ensure hover detection works
            # Note: Fully transparent (rgba 0,0,0,0) doesn't capture hover events
            fig.add_trace(go.Scatter(
                x=x_coords, y=y_coords,
                mode='lines',
                name=f'{config} - Obj {obj_id}',
                legendgroup=legend_group,
                line=dict(color=color, width=20), # Wide for hover capture
                opacity=0.01, # Very low but non-zero to capture hover
                hovertemplate=line_hover_text,
                showlegend=False,
                hoverlabel=dict(bgcolor=color, font_size=12)
            ))
            
            # Trace 3: Markers (for point hover) - Shape by Object
            marker_sizes = [6] * len(x_coords) # Intermediate points big enough
            marker_sizes[0] = 10 # Start point bigger
            marker_sizes[-1] = 0 # Hide last marker (replaced by arrow)
            
            fig.add_trace(go.Scatter(
                x=x_coords, y=y_coords,
                mode='markers',
                name=f'{config} - Obj {obj_id}',
                legendgroup=legend_group,
                marker=dict(
                    size=marker_sizes,
                    color=color,
                    symbol=marker_shape
                ),
                customdata=timestamps,
                hovertemplate=point_hover_template,
                showlegend=False,
                hoverinfo='text'
            ))
            
            # Add arrow at the end as a separate trace with a correctly oriented symbol
            # User request: "end point of the trajectory should be an arrow in the direction of the last route"
            # User request: "arrows at the end are not perfect yet. They donot follow the direction of the last movement"
            # User request: "Can you give more detail on how you calculate the direction"
            
            if len(x_coords) >= 2:
                # 1. Calculate the vector of the last segment
                dx = x_coords[-1] - x_coords[-2]
                dy = y_coords[-1] - y_coords[-2]
                
                # 2. Calculate the angle of this vector in degrees
                # atan2 returns angle in radians where 0° = East (positive X), 90° = North (positive Y)
                # This follows the standard mathematical convention (counterclockwise from East)
                angle_rad = np.arctan2(dy, dx)
                angle_deg = np.degrees(angle_rad)
                
                # 3. Adjust for Plotly's marker angle system:
                # - Plotly's angle parameter rotates the marker CLOCKWISE from its default orientation
                # - The 'triangle-up' symbol points UP (North, 90°) by default
                # - We want the arrow to point in the direction of movement (angle_deg from East)
                # - To rotate from UP (90°) to our desired direction (angle_deg):
                #   If angle_deg = 0° (East), we need to rotate 90° clockwise -> marker_angle = 90
                #   If angle_deg = 90° (North), no rotation needed -> marker_angle = 0
                #   If angle_deg = 180° (West), rotate 270° clockwise (or -90°) -> marker_angle = -90
                #   If angle_deg = -90° (South), rotate 180° clockwise -> marker_angle = 180
                # Formula: marker_angle = 90 - angle_deg (for clockwise rotation from North to target)
                marker_angle = 90 - angle_deg

                fig.add_trace(go.Scatter(
                    x=[x_coords[-1]],
                    y=[y_coords[-1]],
                    mode='markers',
                    marker=dict(
                        symbol='triangle-up', # Clear arrow head
                        color=color,
                        size=12, 
                        angle=marker_angle
                    ),
                    showlegend=False,
                    legendgroup=legend_group,
                    customdata=[timestamps[-1]],
                    hovertemplate=point_hover_template
                ))

    # Initial view and "Reset axes" cover all trajectories (and the court, if drawn)
    data_traces = [t for t in fig.data if t.x is not None and t.y is not None]
    fit_axes_to_data(fig, [v for t in data_traces for v in t.x], [v for t in data_traces for v in t.y])
    return fig

# Create animated visualization with Plotly frames
def visualize_animated(df, selected_configs, selected_objects, start_time, end_time, 
                       aggregation_type, temporal_resolution, court_type='Football', 
                       animation_speed=200, use_interpolation=False, interpolation_steps=5):
    """Create smooth animation using Plotly's built-in animation"""
    
    # Get unique time steps from the data
    original_time_steps = sorted(df[(df['tst'] >= start_time) & (df['tst'] <= end_time)]['tst'].unique())

    # If there are too many unique time steps, sample them for performance (keep first and last)
    max_frames = 80
    if len(original_time_steps) == 0:
        # Fallback to linspace if no data
        original_time_steps = list(np.linspace(start_time, end_time, 50))
    elif len(original_time_steps) > max_frames and not use_interpolation:
        # Only sample if not using interpolation
        indices = np.linspace(0, len(original_time_steps) - 1, max_frames).astype(int)
        original_time_steps = [original_time_steps[i] for i in indices]
    
    # If interpolation is enabled, create interpolated time steps for smoother animation
    if use_interpolation and len(original_time_steps) > 1:
        time_steps = []
        for i in range(len(original_time_steps) - 1):
            t_start = original_time_steps[i]
            t_end = original_time_steps[i + 1]
            # Add intermediate time steps
            for step in range(interpolation_steps):
                alpha = step / interpolation_steps
                time_steps.append(t_start + alpha * (t_end - t_start))
        time_steps.append(original_time_steps[-1])  # Add the last timestamp
        
        # Limit total frames to avoid performance issues
        if len(time_steps) > max_frames * 2:
            indices = np.linspace(0, len(time_steps) - 1, max_frames * 2).astype(int)
            time_steps = [time_steps[i] for i in indices]
    else:
        time_steps = original_time_steps
    
    # Initialize frames list
    frames = []
    
    # Create initial figure with court background and fixed dimensions
    fig = create_pitch_figure(court_type)
    
    # Count static traces (court markings like net posts) to preserve them
    num_static_traces = len(fig.data)
    
    # === OPTION A: Color by Configuration, Style by Object ===
    # Colorblind-friendly Okabe-Ito palette for CONFIGURATIONS
    config_palette = ['#0072B2', '#F0E442', '#56B4E9', '#CC79A7', '#D55E00', '#E69F00', '#000000']
    
    # Line styles for OBJECTS (for consistency with static view)
    object_line_styles = ['solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot']
    
    # Marker shapes for OBJECTS
    object_marker_shapes = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'x']
    
    # Build config -> color mapping (deterministic by config index in selection)
    config_color_map = {}
    for idx, config in enumerate(selected_configs):
        config_color_map[config] = config_palette[idx % len(config_palette)]
    
    # Build object -> style mapping (same structure as static view for consistency)
    object_style_map = {}
    for idx, obj_id in enumerate(selected_objects):
        object_style_map[obj_id] = {
            'line_style': object_line_styles[idx % len(object_line_styles)],
            'marker_shape': object_marker_shapes[idx % len(object_marker_shapes)]
        }
    
    # Pre-calculate all interpolated data to speed up frame generation
    # Structure: data_cache[config][obj_id] = list of points
    data_cache = {}
    
    for config in selected_configs:
        data_cache[config] = {}
        config_data = df[df['config_source'] == config]
        
        for obj_id in selected_objects:
            obj_data = config_data[config_data['obj'] == obj_id]
            obj_data_extended = obj_data[(obj_data['tst'] >= start_time)]
            obj_data_extended = obj_data_extended.sort_values('tst')
            
            if len(obj_data_extended) > 0:
                all_points = obj_data_extended[['x', 'y', 'tst']].rename(columns={'tst': 'timestamp'}).to_dict('records')
                all_points = aggregate_points(all_points, aggregation_type, temporal_resolution)
                
                if use_interpolation and len(all_points) > 1:
                    all_points = interpolate_points(all_points, interpolation_steps)
                
                data_cache[config][obj_id] = all_points
            else:
                data_cache[config][obj_id] = []

    # Prepare data for all objects at all times
    for frame_idx, current_time in enumerate(time_steps):
        frame_data = []
        
        for config in selected_configs:
            for obj_id in selected_objects:
                # Get cached points
                all_points = data_cache[config].get(obj_id, [])
                
                if not all_points:
                    # Add empty traces to maintain trace count/order
                    frame_data.append(go.Scatter(x=[], y=[], mode='lines')) # Trail
                    frame_data.append(go.Scatter(x=[], y=[], mode='markers')) # Head
                    continue
                
                # Filter points up to current_time
                points = [p for p in all_points if p['timestamp'] <= current_time]
                
                # Interpolate to exact current_time if needed
                if use_interpolation and len(points) > 0 and points[-1]['timestamp'] < current_time:
                    next_points = [p for p in all_points if p['timestamp'] > current_time]
                    if next_points:
                        prev_point = points[-1]
                        next_point = next_points[0]
                        time_diff = next_point['timestamp'] - prev_point['timestamp']
                        if time_diff > 0:
                            alpha = (current_time - prev_point['timestamp']) / time_diff
                            interpolated_point = {
                                'x': prev_point['x'] + alpha * (next_point['x'] - prev_point['x']),
                                'y': prev_point['y'] + alpha * (next_point['y'] - prev_point['y']),
                                'timestamp': current_time
                            }
                            points.append(interpolated_point)
                
                if len(points) == 0:
                    frame_data.append(go.Scatter(x=[], y=[], mode='lines'))
                    frame_data.append(go.Scatter(x=[], y=[], mode='markers'))
                    continue
                
                # Prepare trace properties
                color = config_color_map.get(config, '#0072B2')
                obj_style = object_style_map.get(obj_id, {'line_style': 'solid', 'marker_shape': 'circle'})
                line_style = obj_style['line_style']
                marker_shape = obj_style['marker_shape'] # Default shape
                legend_group = f'{config} | Obj {obj_id}'
                
                x_coords = [p['x'] for p in points]
                y_coords = [p['y'] for p in points]
                current_point = points[-1]

                # Give the trail the same number of points in every frame (pad with the current
                # position). Plotly only tweens a line between frames when the point count is
                # unchanged; otherwise it redraws the longer line instantly while the head is still
                # transitioning, so the line appears ahead of the head.
                trail_length = len(all_points) + 1  # all points plus one interpolated point at current_time
                padding = trail_length - len(points)
                trail_x = x_coords + [current_point['x']] * padding
                trail_y = y_coords + [current_point['y']] * padding
                
                # Calculate arrow angle if we have at least 2 points
                marker_angle = 0
                final_marker_symbol = marker_shape
                
                if len(points) >= 2:
                    dx = x_coords[-1] - x_coords[-2]
                    dy = y_coords[-1] - y_coords[-2]
                    if dx != 0 or dy != 0:
                        angle_rad = np.arctan2(dy, dx)
                        angle_deg = np.degrees(angle_rad)
                        # Use triangle-up as arrow and rotate it
                        final_marker_symbol = 'triangle-up'
                        marker_angle = 90 - angle_deg
                
                # Trace 1: Trail (Line)
                frame_data.append(go.Scatter(
                    x=trail_x, y=trail_y,
                    mode='lines',
                    name=f'{config} - Obj {obj_id}',
                    legendgroup=legend_group,
                    # simplify=False: Plotly otherwise drops the padded duplicate points, so the drawn
                    # point count changes between frames, the path cannot be tweened and the line
                    # jumps to its new end while the head is still moving (line ahead of the object)
                    line=dict(color=color, width=2, dash=line_style, simplify=False),
                    showlegend=(frame_idx == 0), # Show legend only on first frame (initial state)
                    hoverinfo='skip'
                ))
                
                # Trace 2: Head (Marker/Arrow)
                frame_data.append(go.Scatter(
                    x=[current_point['x']], y=[current_point['y']],
                    mode='markers',
                    marker=dict(
                        size=12, 
                        color=color, 
                        symbol=final_marker_symbol,
                        angle=marker_angle
                    ),
                    name=f'{config} - Obj {obj_id}',
                    legendgroup=legend_group,
                    showlegend=False,
                    hovertemplate=f'Object {obj_id}<br>Config: {config}<br>{format_tst(current_time)}<br>x: {current_point["x"]:.2f}m<br>y: {current_point["y"]:.2f}m<extra></extra>'
                ))
        
        # Create frame
        # We must specify which traces to update using the 'traces' argument
        # The indices start after the static traces
        trace_indices = list(range(num_static_traces, num_static_traces + len(frame_data)))
        
        frames.append(go.Frame(
            data=frame_data,
            name=str(frame_idx),
            traces=trace_indices
        ))
    
    # Add initial frame data to figure (these are the visible traces before animation starts)
    if frames:
        fig.add_traces(frames[0].data)
    else:
        # If no frames (no data), add empty traces to match structure
        for config in selected_configs:
            for obj_id in selected_objects:
                fig.add_trace(go.Scatter(x=[], y=[], mode='lines', name=f'{config} - Obj {obj_id}'))
                fig.add_trace(go.Scatter(x=[], y=[], mode='markers', showlegend=False))
    
    # Add frames to figure
    fig.frames = frames
    
    # Add frames to figure
    fig.frames = frames

    # Fix the axes to the spatial extent of the whole episode (plus court, if drawn),
    # so the animation is not zoomed to the first frame only
    episode_points = [p for config_points in data_cache.values() for points in config_points.values()
                      for p in points if p['timestamp'] <= end_time]
    fit_axes_to_data(fig, [p['x'] for p in episode_points], [p['y'] for p in episode_points])

    # Add animation controls
    # Set transition duration to create smooth movement between frames
    # Use 80% of animation_speed for smooth transitions without overlap
    transition_duration = int(animation_speed * 0.8)
    
    # IMPORTANT: Use redraw=False to prevent full plot refresh (flickering)
    # This updates only the data points, which is much smoother and keeps the background stable
    fig.update_layout(
        updatemenus=[{
            'type': 'buttons',
            'showactive': False,
            'buttons': [
                {
                    'label': 'Play',
                    'method': 'animate',
                    'args': [None, {
                        'frame': {'duration': animation_speed, 'redraw': False},
                        'fromcurrent': True,
                        'mode': 'immediate',
                        'transition': {'duration': transition_duration, 'easing': 'linear'}
                    }]
                },
                {
                    'label': 'Pause',
                    'method': 'animate',
                    'args': [[None], {
                        'frame': {'duration': 0, 'redraw': False},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                }
            ],
            'x': 0.1,
            'y': 1.15,
            'xanchor': 'left',
            'yanchor': 'top',
            # Explicit high-contrast colours, independent of Streamlit's light/dark theme
            'bgcolor': '#f0f2f6',
            'bordercolor': '#8a8d99',
            'borderwidth': 1,
            'font': {'color': MAP_LABEL_COLOR, 'size': 13}
        }],
        sliders=[{
            'active': 0,
            'bgcolor': '#f0f2f6',
            'bordercolor': '#8a8d99',
            'activebgcolor': '#ff4b4b',
            'font': {'color': MAP_LABEL_COLOR},
            'currentvalue': {'font': {'color': MAP_LABEL_COLOR}},
            'tickcolor': MAP_LABEL_COLOR,
            'steps': [
                {
                    'args': [[f.name], {
                        'frame': {'duration': 0, 'redraw': False},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }],
                    'label': format_tst(time_steps[i]),
                    'method': 'animate'
                }
                for i, f in enumerate(frames)
            ],
            'x': 0.1,
            'len': 0.85,
            'xanchor': 'left',
            'y': 0,
            'yanchor': 'top'
        }]
    )
    
    return fig

# Visualize at specific time
def visualize_at_time(df, selected_configs, selected_objects, current_time, 
                      start_time, aggregation_type, temporal_resolution, court_type='Football',
                      use_interpolation=False, interpolation_steps=5):
    """Create visualisation at specific time point
    
    Option A: Colour by Configuration, Style by Object
    """
    fig = create_pitch_figure(court_type)
    
    # === OPTION A: Color by Configuration, Style by Object ===
    config_palette = ['#0072B2', '#F0E442', '#56B4E9', '#CC79A7', '#D55E00', '#E69F00', '#000000']
    object_line_styles = ['solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot']
    object_marker_shapes = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'x']
    
    config_color_map = {}
    for idx, config in enumerate(selected_configs):
        config_color_map[config] = config_palette[idx % len(config_palette)]
    
    object_style_map = {}
    for idx, obj_id in enumerate(selected_objects):
        object_style_map[obj_id] = {
            'line_style': object_line_styles[idx % len(object_line_styles)],
            'marker_shape': object_marker_shapes[idx % len(object_marker_shapes)]
        }
    
    for config in selected_configs:
        config_data = df[df['config_source'] == config]
        
        for obj_id in selected_objects:
            obj_data = config_data[config_data['obj'] == obj_id]
            # Get all data from start to beyond current_time for interpolation
            obj_data_extended = obj_data[(obj_data['tst'] >= start_time)]
            obj_data_extended = obj_data_extended.sort_values('tst')
            
            if len(obj_data_extended) == 0:
                continue
            
            # Get all available points for interpolation
            all_points = obj_data_extended[['x', 'y', 'tst']].rename(columns={'tst': 'timestamp'}).to_dict('records')
            all_points = aggregate_points(all_points, aggregation_type, temporal_resolution)
            
            if len(all_points) == 0:
                continue
            
            # Apply interpolation if enabled
            if use_interpolation and len(all_points) > 1:
                all_points = interpolate_points(all_points, interpolation_steps)
            
            # Now filter to show only up to current_time
            points = [p for p in all_points if p['timestamp'] <= current_time]
            
            # If current_time is between two points, interpolate to exact current_time
            if use_interpolation and len(points) > 0 and points[-1]['timestamp'] < current_time:
                # Find the next point after current_time
                next_points = [p for p in all_points if p['timestamp'] > current_time]
                if next_points:
                    prev_point = points[-1]
                    next_point = next_points[0]
                    # Interpolate to exact current_time
                    time_diff = next_point['timestamp'] - prev_point['timestamp']
                    if time_diff > 0:
                        alpha = (current_time - prev_point['timestamp']) / time_diff
                        interpolated_point = {
                            'x': prev_point['x'] + alpha * (next_point['x'] - prev_point['x']),
                            'y': prev_point['y'] + alpha * (next_point['y'] - prev_point['y']),
                            'timestamp': current_time
                        }
                        points.append(interpolated_point)
            
            if len(points) == 0:
                continue
            
            x_coords = [p['x'] for p in points]
            y_coords = [p['y'] for p in points]
            
            # Option A: Color by Config, Style by Object
            color = config_color_map.get(config, '#0072B2')
            line_style = object_style_map[obj_id]['line_style']
            marker_shape = object_style_map[obj_id]['marker_shape']
            legend_group = f'{config} | Obj {obj_id}'
            
            # Draw trajectory with line style by object
            fig.add_trace(go.Scatter(
                x=x_coords, y=y_coords,
                mode='lines',
                name=f'{config} - Obj {obj_id}',
                legendgroup=legend_group,
                line=dict(color=color, width=2, dash=line_style),
                showlegend=True
            ))
            
            # Draw current position with marker shape by object
            if points:
                current_point = points[-1]
                fig.add_trace(go.Scatter(
                    x=[current_point['x']], y=[current_point['y']],
                    mode='markers',
                    marker=dict(size=12, color=color, symbol=marker_shape),
                    name=f'Current Obj {obj_id}',
                    legendgroup=legend_group,
                    showlegend=False,
                    hovertemplate=f'Object {obj_id}<br>Config: {config}<br>{format_tst(current_time)}<br>x: {current_point["x"]:.2f}m<br>y: {current_point["y"]:.2f}m<extra></extra>'
                ))
    
    return fig

# ---------------------------------------------------------------------------
# Point size and clustering (Visual Exploration tab)
# ---------------------------------------------------------------------------
PSC_COLOURS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#56B4E9',
               '#F0E442', '#000000', '#882255', '#44AA99']


def psc_colour(cluster_id):
    return PSC_COLOURS[cluster_id % len(PSC_COLOURS)]


@st.cache_data(show_spinner=False, max_entries=20)
def psc_hierarchy_and_curve(signature, xy, method, max_clusters):
    """Distances, hierarchy and silhouette curve; keyed on the full data and settings identity."""
    _, D, Z = psc.compute_hierarchy(xy, method)
    return D, Z, psc.silhouette_curve(D, Z, max_clusters)


@st.cache_data(show_spinner=False, max_entries=50)
def psc_extra_score(signature, xy, method, k):
    """Silhouette of the current partition when it lies outside the search range."""
    _, D, Z = psc.compute_hierarchy(xy, method)
    cuts = psc.reachable_cuts(Z)
    if k not in cuts:
        return None
    return {'k': k, 'cut': cuts[k], 'score': psc.mean_silhouette(D, psc.cut_at_distance(Z, cuts[k]))}


def psc_scatter_figure(points, labels, d, court_type):
    """Small point centres plus circles of diameter d drawn in data coordinates (radius d/2)."""
    fig = create_pitch_figure(court_type)
    theta = np.linspace(0, 2 * np.pi, 49)
    r = d / 2
    for cid in np.unique(labels):
        sub = points[labels == cid]
        colour = psc_colour(int(cid))
        if r > 0:
            cx, cy = [], []
            for x, y in zip(sub['x'], sub['y']):
                cx += list(x + r * np.cos(theta)) + [None]
                cy += list(y + r * np.sin(theta)) + [None]
            fig.add_trace(go.Scatter(x=cx, y=cy, mode='lines', fill='toself', fillcolor=colour,
                                     opacity=0.18, line=dict(color=colour, width=1), hoverinfo='skip',
                                     showlegend=False, legendgroup=f'c{cid}'))
        fig.add_trace(go.Scatter(
            x=sub['x'], y=sub['y'], mode='markers', name=f'Cluster {cid + 1} ({len(sub)})',
            legendgroup=f'c{cid}', marker=dict(size=6, color=colour, line=dict(color='white', width=1)),
            customdata=np.stack([sub['point_id'], sub['config'].astype(str), sub['obj'].astype(str),
                                 sub['tst_info'], sub['source']], axis=-1),
            hovertemplate=('<b>%{customdata[0]}</b><br>Cluster ' + str(cid + 1) +
                           '<br>Configuration: %{customdata[1]}<br>Object: %{customdata[2]}'
                           '<br>%{customdata[3]}<br>Position: %{customdata[4]}'
                           '<br>x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>')))
    # Equal scale on both axes, so a circle stays a circle and d means the same in x and y
    fig.update_yaxes(scaleanchor='x', scaleratio=1)
    fig.update_layout(uirevision='psc-scatter', legend_title_text='Cluster (points)')
    fit_axes_to_data(fig, list(points['x'] - r) + list(points['x'] + r),
                     list(points['y'] - r) + list(points['y'] + r))
    return fig


def psc_dendrogram_figure(Z, labels, d, points):
    segments, order = psc.dendrogram_segments(Z, labels, d)
    fig = go.Figure()
    groups = {}
    for s in segments:
        groups.setdefault(s['cluster'], ([], []))
        groups[s['cluster']][0].extend(s['xs'] + [None])
        groups[s['cluster']][1].extend(s['ys'] + [None])
    for cid, (xs, ys) in groups.items():
        colour = '#9E9E9E' if cid is None else psc_colour(cid)
        name = 'Above the cut' if cid is None else f'Cluster {cid + 1}'
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines', line=dict(color=colour, width=1.5),
                                 name=name, hoverinfo='skip', showlegend=False))
    fig.add_hline(y=d, line=dict(color='#D55E00', dash='dash'),
                  annotation_text=f'cut at d = {d:.3g}', annotation_position='top left')
    n = len(order)
    fig.update_layout(template='plotly_white', height=380, margin=dict(l=50, r=20, t=30, b=40),
                      xaxis=dict(showticklabels=n <= 40, tickvals=[10 * i + 5 for i in range(n)],
                                 ticktext=[points['point_id'].iloc[i] for i in order], tickangle=-60,
                                 title='points (leaf order)' if n > 40 else None),
                      yaxis=dict(title='merge distance (data units)', rangemode='tozero'))
    return fig


def psc_silhouette_figure(curve, current_k, best_k):
    fig = go.Figure()
    ks = [c['k'] for c in curve]
    scores = [c['score'] for c in curve]
    colours = ['#D55E00' if k == current_k else ('#009E73' if k == best_k else '#0072B2') for k in ks]
    fig.add_trace(go.Scatter(x=ks, y=scores, mode='lines+markers', line=dict(color='#9E9E9E'),
                             marker=dict(size=[13 if k in (current_k, best_k) else 8 for k in ks], color=colours),
                             hovertemplate='%{x} clusters<br>mean silhouette %{y:.4f}<extra></extra>',
                             showlegend=False))
    fig.update_layout(template='plotly_white', height=380, margin=dict(l=50, r=20, t=30, b=40),
                      xaxis=dict(title='number of clusters (reachable by a distance cut)', tickvals=ks),
                      yaxis=dict(title='mean silhouette score'))
    return fig


def render_point_size_clustering(df, selected_configs, selected_objects, start_time, end_time, court_type):
    """Visual Exploration tab: point diameter versus hierarchical clustering and silhouette scores."""
    st.markdown("### Point size and clustering", help=psc.HELP)
    with st.expander("About this view"):
        st.markdown(psc.HELP)
    if not st.toggle("Calculate this view", key="psc_enabled",
                     help="Distances and the hierarchy are only calculated when this is switched on."):
        st.caption("Switch on to calculate the distances, the hierarchy and the silhouette scores for the "
                   "current selection.")
        return
    if start_time > end_time:
        st.warning("Start time is after end time: adjust the time range.")
        return

    c1, c2 = st.columns(2)
    with c1:
        mode = st.radio("One point represents", psc.MODES, format_func=psc.MODE_LABELS.get, key="psc_mode")
    with c2:
        method = st.radio("Linkage", psc.LINKAGES, format_func=psc.LINKAGE_LABELS.get, key="psc_linkage",
                          horizontal=True)

    time_stamp = None
    if mode == 'time_point':
        in_range = df[df['config_source'].isin(selected_configs) & df['obj'].isin(selected_objects)
                      & (df['tst'] >= start_time) & (df['tst'] <= end_time)]
        stamps = sorted(in_range['tst'].dropna().unique())
        if not stamps:
            st.info("No measured time stamps in the selected time range for these configurations and objects.")
            return
        if len(stamps) == 1:
            time_stamp = stamps[0]
            st.caption(f"Only one measured time stamp in the selected range: {time_stamp:g}.")
        else:
            if st.session_state.get('psc_time') not in stamps:
                st.session_state['psc_time'] = stamps[0]
            time_stamp = st.select_slider("Time stamp (measured values only)", options=stamps,
                                          format_func=lambda v: f"{v:g}", key="psc_time")

    points, report = psc.build_points(df, selected_configs, selected_objects, start_time, end_time,
                                      mode, time_stamp)
    n = len(points)
    dataset = ", ".join(st.session_state.get('uploaded_filenames') or []) or "loaded data"
    st.caption(f"Dataset: {dataset} · {len(selected_configs)} configuration(s) × {len(selected_objects)} "
               f"object(s) · tst {start_time:g}–{end_time:g} · {psc.MODE_LABELS[mode]}"
               f"{f' at tst {time_stamp:g}' if time_stamp is not None else ''} · "
               f"coordinates x, y in data units (shown as metres in this app) · **{n} points used**")
    notes = []
    if report['invalid_rows']:
        notes.append(f"{report['invalid_rows']} of {report['selected_rows']} selected rows have missing or "
                     f"invalid coordinates and were left out")
    if report['pairs_without_position']:
        notes.append(f"{report['pairs_without_position']} of {report['pairs_requested']} configuration/object "
                     f"pairs have no {'measurement at this time stamp' if mode == 'time_point' else 'valid position in this interval'}")
    if notes:
        st.warning("; ".join(notes) + ". No values were filled in.")
    if n < 2:
        st.info("At least two points are needed for clustering. Select more configurations or objects, "
                "or a different time stamp or interval.")
        return
    if n > psc.MAX_POINTS:
        st.error(f"{n} points exceed the safe limit of {psc.MAX_POINTS}. Select fewer configurations or objects, "
                 f"or use the mean position over the interval. No sample is taken.")
        return
    warning = psc.coordinate_warning(points['x'], points['y'])
    if warning:
        st.warning(warning)

    xy = points[['x', 'y']].to_numpy(float)
    max_k_limit = max(2, min(30, n - 1))
    max_clusters = st.number_input("Highest number of clusters evaluated for silhouette scores",
                                   min_value=2, max_value=max_k_limit,
                                   value=min(psc.DEFAULT_MAX_CLUSTERS, max_k_limit), step=1, key="psc_max_k")
    signature = psc.data_signature(points, method, int(max_clusters))
    with st.spinner("Calculating distances, hierarchy and silhouette scores..."):
        D, Z, curve = psc_hierarchy_and_curve(signature, xy, method, int(max_clusters))

    max_dist = float(D.max())
    if max_dist <= 0:
        st.info("All points coincide, so there is no group structure to explore.")
        return
    # The diameter key follows the points (not the linkage), so switching linkage keeps d
    d_key = "psc_diameter_" + psc.data_signature(points, '', 0)[:12]
    d = st.slider("Point diameter d (data units)", min_value=0.0, max_value=float(np.ceil(max_dist * 100) / 100),
                  value=float(round(0.1 * max_dist, 3)), step=max(round(max_dist / 500, 4), 0.0001),
                  format="%.3f", key=d_key,
                  help="Circles have radius d/2 in the same coordinates as the points. Two points are linked "
                       "when their distance is at most d, so their circles overlap or touch.")

    labels = psc.canonical_labels(psc.cut_at_distance(Z, d))
    k_cut = int(labels.max() + 1)
    n_comp, comp = psc.circle_components(D, d)
    match = psc.same_partition(labels, comp)

    current = psc.mean_silhouette(D, labels)
    curve = list(curve)
    if 2 <= k_cut <= n - 1 and k_cut not in [c['k'] for c in curve]:
        extra = psc_extra_score(signature, xy, method, k_cut)
        if extra is not None:
            curve = sorted(curve + [extra], key=lambda c: c['k'])
    scored = [c for c in curve if c['score'] is not None]
    best = max(scored, key=lambda c: c['score']) if scored else None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clusters at cut d", k_cut)
    m2.metric("Groups of linked circles", n_comp)
    m3.metric("Partitions identical", "yes" if match else "no")
    m4.metric("Mean silhouette (current)", "undefined" if current is None else f"{current:.4f}")
    if method == 'single' and not match:
        st.error("Single linkage should match the linked circles exactly. Please report this selection.")
    elif method != 'single':
        st.caption(f"With {psc.LINKAGE_LABELS[method].lower()}, the clusters at distance d need not equal the groups "
                   "of linked circles.")
    if current is None:
        st.caption("The silhouette score is undefined for one cluster or for as many clusters as points.")

    fig = psc_scatter_figure(points, labels, d, court_type)
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG, key="psc_scatter")
    if k_cut > len(PSC_COLOURS):
        st.caption(f"{k_cut} clusters share {len(PSC_COLOURS)} colours; the hover text gives each cluster number.")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown(f"**Dendrogram ({psc.LINKAGE_LABELS[method].lower()}, Euclidean)**")
        st.plotly_chart(psc_dendrogram_figure(Z, labels, d, points), use_container_width=True,
                        config=PLOTLY_CONFIG, key="psc_dendrogram")
    with g2:
        st.markdown("**Mean silhouette per number of clusters**")
        if curve:
            st.plotly_chart(psc_silhouette_figure(curve, k_cut, best['k'] if best else None),
                            use_container_width=True, config=PLOTLY_CONFIG, key="psc_silhouette")
        else:
            st.info("No partition with 2 or more clusters is reachable within this search range.")
    evaluated = ", ".join(str(c['k']) for c in curve) or "none"
    reachable = psc.reachable_cuts(Z)
    skipped = [k for k in range(2, int(max_clusters) + 1) if k not in reachable and k <= n - 1]
    st.caption(f"Evaluated cluster counts: {evaluated}."
               + (f" Not reachable by a distance cut (tied merge distances): {', '.join(map(str, skipped))}."
                  if skipped else "")
               + (f" Highest mean silhouette among these: {best['k']} clusters ({best['score']:.4f}), under these "
                  "settings only." if best else "")
               + " Orange: current cut; green: highest evaluated score.")

    table = points[['point_id', 'config', 'obj', 'x', 'y', 'tst_info', 'source']].copy()
    table.insert(1, 'cluster', labels + 1)
    table.insert(2, 'circle_group', psc.canonical_labels(comp) + 1)
    with st.expander("Points and cluster labels"):
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button("Download points and labels (CSV)", table.to_csv(index=False),
                           file_name=f"point_size_clustering_{method}_d{d:.3f}.csv", mime="text/csv",
                           key="psc_download")


# Calculate average position
def visualize_average_position(df, selected_configs, selected_objects, start_time, end_time, court_type='Football'):
    """Calculate and visualise average positions
    
    Option A: Colour by Configuration, Style by Object
    """
    fig = create_pitch_figure(court_type)
    
    all_avg_x = []
    all_avg_y = []
    
    # === OPTION A: Color by Configuration, Style by Object ===
    config_palette = ['#0072B2', '#F0E442', '#56B4E9', '#CC79A7', '#D55E00', '#E69F00', '#000000']
    object_marker_shapes = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'x']
    
    config_color_map = {}
    for idx, config in enumerate(selected_configs):
        config_color_map[config] = config_palette[idx % len(config_palette)]
    
    object_style_map = {}
    for idx, obj_id in enumerate(selected_objects):
        object_style_map[obj_id] = object_marker_shapes[idx % len(object_marker_shapes)]
    
    for config in selected_configs:
        config_data = df[df['config_source'] == config]
        
        for obj_id in selected_objects:
            obj_data = config_data[config_data['obj'] == obj_id]
            obj_data = obj_data[(obj_data['tst'] >= start_time) & (obj_data['tst'] <= end_time)]
            
            if len(obj_data) > 0:
                avg_x = obj_data['x'].mean()
                avg_y = obj_data['y'].mean()
                
                all_avg_x.append(avg_x)
                all_avg_y.append(avg_y)
                
                # Option A: Color by Config, Marker Shape by Object
                color = config_color_map.get(config, '#0072B2')
                marker_shape = object_style_map.get(obj_id, 'circle')
                legend_group = f'{config} | Obj {obj_id}'
                
                fig.add_trace(go.Scatter(
                    x=[avg_x], y=[avg_y],
                    mode='markers+text',
                    marker=dict(size=15, color=color, symbol=marker_shape),
                    text=[f'Obj {obj_id}'],
                    textposition="top center",
                    textfont=dict(color=MAP_LABEL_COLOR),
                    name=f'{config} - Obj {obj_id} Avg',
                    legendgroup=legend_group,
                    hovertemplate=(
                        f'Avg Object {obj_id}<br>Config: {config}<br>'
                        f'x: {avg_x:.2f}m<br>y: {avg_y:.2f}m<extra></extra>'
                    )
                ))
    
    # Overall average
    if all_avg_x:
        overall_avg_x = np.mean(all_avg_x)
        overall_avg_y = np.mean(all_avg_y)
        
        fig.add_trace(go.Scatter(
            x=[overall_avg_x], y=[overall_avg_y],
            mode='markers+text',
            marker=dict(size=20, color='black', symbol='star'),
            text=['Overall Avg'],
            textposition="top center",
            textfont=dict(color=MAP_LABEL_COLOR),
            name='Overall Average',
            hovertemplate=f'Overall Average<br>x: {overall_avg_x:.2f}m<br>y: {overall_avg_y:.2f}m<extra></extra>'
        ))
    
    return fig

# ============================================================================
# DTW (DYNAMIC TIME WARPING) FUNCTION
# ============================================================================

def dtw_distance(traj1, traj2):
    """
    Compute Dynamic Time Warping distance between two trajectories.
    
    Parameters:
    -----------
    traj1 : numpy array of shape (n, 2) - first trajectory with x, y coordinates
    traj2 : numpy array of shape (m, 2) - second trajectory with x, y coordinates
    
    Returns:
    --------
    float : DTW distance between the two trajectories
    """
    n, m = len(traj1), len(traj2)
    
    # Initialize DTW matrix with infinity
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0
    
    # Fill the DTW matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # Euclidean distance between points
            cost = np.sqrt(np.sum((traj1[i-1] - traj2[j-1])**2))
            
            # Take minimum of three possible paths
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i-1, j],      # insertion
                dtw_matrix[i, j-1],      # deletion
                dtw_matrix[i-1, j-1]     # match
            )
    
    return dtw_matrix[n, m]

# ============================================================================
# CLUSTERING FUNCTIONS (OLD - For Visual Exploration)
# ============================================================================

def extract_trajectory_features_old(df, obj_id, config, start_time, end_time):
    """Extract general properties features from a trajectory (old version for Visual Exploration)"""
    obj_data = df[(df['obj'] == obj_id) & 
                  (df['config_source'] == config) &
                  (df['tst'] >= start_time) & 
                  (df['tst'] <= end_time)].sort_values('tst')
    
    if len(obj_data) < 2:
        return None
    
    # Calculate features
    coords = obj_data[['x', 'y']].values
    times = obj_data['tst'].values
    
    # Distance traveled
    distances = np.sqrt(np.sum(np.diff(coords, axis=0)**2, axis=1))
    total_distance = np.sum(distances)
    
    # Duration
    duration = times[-1] - times[0]
    
    # Average speed
    avg_speed = total_distance / duration if duration > 0 else 0
    
    # Max speed
    time_diffs = np.diff(times)
    speeds = distances / time_diffs
    speeds = speeds[time_diffs > 0]
    max_speed = np.max(speeds) if len(speeds) > 0 else 0
    
    # Displacement (straight line from start to end)
    displacement = np.sqrt((coords[-1][0] - coords[0][0])**2 + 
                          (coords[-1][1] - coords[0][1])**2)
    
    # Sinuosity (how curved the path is)
    sinuosity = total_distance / displacement if displacement > 0 else 1
    
    # Bounding box area
    x_range = coords[:, 0].max() - coords[:, 0].min()
    y_range = coords[:, 1].max() - coords[:, 1].min()
    bbox_area = x_range * y_range
    
    # Direction (overall bearing from start to end)
    # Calculate angle in degrees (0° = East, 90° = North, 180° = West, 270° = South)
    dx = coords[-1][0] - coords[0][0]
    dy = coords[-1][1] - coords[0][1]
    direction = np.degrees(np.arctan2(dy, dx))  # Range: -180 to 180
    # Normalize to 0-360 range
    if direction < 0:
        direction += 360
    
    # Start and end positions
    start_x, start_y = coords[0]
    end_x, end_y = coords[-1]
    
    return {
        'obj_id': obj_id,
        'config': config,
        'total_distance': total_distance,
        'duration': duration,
        'avg_speed': avg_speed,
        'max_speed': max_speed,
        'displacement': displacement,
        'sinuosity': sinuosity,
        'bbox_area': bbox_area,
        'direction': direction,
        'start_x': start_x,
        'start_y': start_y,
        'end_x': end_x,
        'end_y': end_y,
        'num_points': len(obj_data)
    }

def dtw_distance(traj1, traj2):
    """Calculate Dynamic Time Warping distance between two trajectories"""
    n, m = len(traj1), len(traj2)
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0
    
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = euclidean(traj1[i-1], traj2[j-1])
            dtw[i, j] = cost + min(dtw[i-1, j], dtw[i, j-1], dtw[i-1, j-1])
    
    return dtw[n, m]

def hausdorff_distance(traj1, traj2):
    """Calculate Hausdorff distance between two trajectories"""
    distances1 = cdist(traj1, traj2, 'euclidean')
    distances2 = cdist(traj2, traj1, 'euclidean')
    
    max_min1 = np.max(np.min(distances1, axis=1))
    max_min2 = np.max(np.min(distances2, axis=1))
    
    return max(max_min1, max_min2)

def chamfer_distance(traj1, traj2):
    """
    Calculate Chamfer distance (average symmetric distance) between two trajectories.
    This is a simple, intuitive measure: for each point in one trajectory, 
    find the nearest point in the other trajectory, then average all these distances.
    Much more robust to outliers than Hausdorff distance.
    """
    distances1 = cdist(traj1, traj2, 'euclidean')
    distances2 = cdist(traj2, traj1, 'euclidean')
    
    # For each point in traj1, find nearest point in traj2
    avg_dist1 = np.mean(np.min(distances1, axis=1))
    
    # For each point in traj2, find nearest point in traj1
    avg_dist2 = np.mean(np.min(distances2, axis=1))
    
    # Symmetric average
    return (avg_dist1 + avg_dist2) / 2

def get_trajectory_coords(df, obj_id, config, start_time, end_time):
    """Get trajectory coordinates for a specific object"""
    obj_data = df[(df['obj'] == obj_id) & 
                  (df['config_source'] == config) &
                  (df['tst'] >= start_time) & 
                  (df['tst'] <= end_time)].sort_values('tst')
    
    if len(obj_data) < 2:
        return None
    
    return obj_data[['x', 'y']].values

def find_moving_flocks(df, selected_configs, selected_objects, start_time, end_time, 
                       distance_threshold, min_duration):
    """Find groups of objects moving together (flocking behaviour)"""
    time_steps = sorted(df[(df['tst'] >= start_time) & (df['tst'] <= end_time)]['tst'].unique())
    
    flocks = []
    current_flocks = {}
    
    for t in time_steps:
        # Get positions of all objects at this time
        positions = {}
        for config in selected_configs:
            for obj_id in selected_objects:
                obj_data = df[(df['obj'] == obj_id) & 
                            (df['config_source'] == config) & 
                            (df['tst'] == t)]
                if len(obj_data) > 0:
                    positions[(config, obj_id)] = obj_data[['x', 'y']].values[0]
        
        if len(positions) < 2:
            continue
        
        # Find clusters at this time step using distance threshold
        obj_keys = list(positions.keys())
        coords = np.array([positions[k] for k in obj_keys])
        
        # Simple distance-based clustering
        groups = []
        used = set()
        
        for i, key1 in enumerate(obj_keys):
            if key1 in used:
                continue
            group = [key1]
            used.add(key1)
            
            for j, key2 in enumerate(obj_keys[i+1:], i+1):
                if key2 in used:
                    continue
                dist = euclidean(coords[i], coords[j])
                if dist <= distance_threshold:
                    group.append(key2)
                    used.add(key2)
            
            if len(group) >= 2:
                groups.append((t, frozenset(group)))
        
        # Track persistent groups
        for t, group in groups:
            group_id = None
            # Check if this group continues from a previous flock
            for flock_id, flock_data in current_flocks.items():
                if group == flock_data['members']:
                    group_id = flock_id
                    flock_data['end_time'] = t
                    break
            
            if group_id is None:
                # New flock
                flock_id = len(flocks)
                current_flocks[flock_id] = {
                    'members': group,
                    'start_time': t,
                    'end_time': t
                }
    
    # Filter flocks by minimum duration
    valid_flocks = []
    for flock_data in current_flocks.values():
        duration = flock_data['end_time'] - flock_data['start_time']
        if duration >= min_duration:
            valid_flocks.append(flock_data)
    
    return valid_flocks

def calculate_speed_trajectory(df, obj_id, config, start_time, end_time):
    """Calculate speed at each point in a trajectory"""
    obj_data = df[(df['obj'] == obj_id) & 
                  (df['config_source'] == config) &
                  (df['tst'] >= start_time) & 
                  (df['tst'] <= end_time)].sort_values('tst')
    
    if len(obj_data) < 2:
        return None
    
    coords = obj_data[['x', 'y']].values
    times = obj_data['tst'].values
    
    distances = np.sqrt(np.sum(np.diff(coords, axis=0)**2, axis=1))
    time_diffs = np.diff(times)
    
    speeds = np.zeros(len(obj_data))
    speeds[1:] = distances / time_diffs
    
    return speeds

def grid_based_clustering(df, selected_configs, selected_objects, start_time, end_time, grid_size):
    """Cluster trajectories based on which grid cells they pass through"""
    from collections import defaultdict
    
    # Determine grid bounds
    x_min, x_max = df['x'].min(), df['x'].max()
    y_min, y_max = df['y'].min(), df['y'].max()
    
    # Create grid
    trajectory_grids = {}
    
    for config in selected_configs:
        for obj_id in selected_objects:
            obj_data = df[(df['obj'] == obj_id) & 
                        (df['config_source'] == config) &
                        (df['tst'] >= start_time) & 
                        (df['tst'] <= end_time)]
            
            if len(obj_data) < 2:
                continue
            
            # Determine which cells this trajectory passes through
            cells = set()
            for _, row in obj_data.iterrows():
                cell_x = int((row['x'] - x_min) / grid_size)
                cell_y = int((row['y'] - y_min) / grid_size)
                cells.add((cell_x, cell_y))
            
            trajectory_grids[(config, obj_id)] = cells
    
    return trajectory_grids

# Create heatmap
def create_heatmap(df):
    """Create pass heatmap using sender_id and receiver_id"""
    # Check if required columns exist
    if 'sender_id' not in df.columns or 'receiver_id' not in df.columns:
        st.error("CSV file must contain 'sender_id' and 'receiver_id' columns for heatmap.")
        return None
    
    # Create pass matrix
    pass_matrix = df.groupby(['sender_id', 'receiver_id']).size().reset_index(name='count')
    
    # Pivot to create matrix
    matrix = pass_matrix.pivot(index='receiver_id', columns='sender_id', values='count').fillna(0)
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix.values,
        x=matrix.columns,
        y=matrix.index,
        colorscale='Reds',
        hovertemplate='Sender: %{x}<br>Receiver: %{y}<br>Count: %{z}<extra></extra>'
    ))
    
    fig.update_layout(
        title='Pass Frequency Heatmap',
        xaxis_title='Sender ID',
        yaxis_title='Receiver ID',
        width=800,
        height=800
    )
    
    return fig

# Main app
APP_AREAS = ["Analysis", "Modelling"]


def use_simulated_for_analysis(csv_text, label, meta):
    """
    Button callback (Modelling): make a simulated run the active dataset. The CSV is read back through the
    application's own loader, so the analysis views get the same internal columns as for an upload. The
    observed dataset's fingerprint is remembered so that its uploader/browser copy does not overwrite the
    simulated data on the next rerun; "Return to observed data" restores it.
    """
    s = st.session_state
    df = modelling_io.load_through_app_loader(csv_text)
    if df is None or df.empty:
        s.simulated_message = "The simulated run has no trajectory rows to analyse."
        return
    previous = s.get('simulated_dataset')
    s.simulated_dataset = {
        'label': label, 'metadata': meta,
        'observed_fingerprint': previous['observed_fingerprint'] if previous else s.get('dataset_fingerprint'),
        'observed_filename': previous['observed_filename'] if previous else s.get('filename'),
    }
    s.data = df
    s.max_time = df['tst'].max()
    s.filename = label
    s.dataset_fingerprint = 'simulated:' + browser_storage.files_hash([(label, csv_text.encode('utf-8'))])
    apply_opening_baseline(df)          # clears every result computed for the previous dataset
    s.app_area = "Analysis"


def return_to_observed_data():
    """Button callback: drop the simulated dataset; the observed upload (if any) is reloaded with its baseline."""
    s = st.session_state
    s.pop('simulated_dataset', None)
    s.data = None
    s.dataset_fingerprint = None          # forces the opening baseline (and cleared results) on reload
    s.filename = None
    for key in DATASET_RESULT_KEYS:
        s.pop(key, None)


def main():
    st.title("Spatiotemporal Analysis and Modelling")
    keep_choices_across_views()

    df = st.session_state.data
    uploaded_files = None
    simulated = st.session_state.get('simulated_dataset')

    # Sidebar
    with st.sidebar:
        st.header("Area")
        app_area = st.radio("Go to", APP_AREAS, key="app_area", horizontal=True,
                            help="Analysis: explore and analyse a dataset. Modelling: generate patterns and movement "
                                 "data from explicit rules (no upload needed).")
        if simulated:
            st.warning(f"Active dataset is **simulated**: {simulated['label']}")
            st.button("Return to observed data", key="btn_return_observed", on_click=return_to_observed_data)
        message = st.session_state.pop('simulated_message', None)
        if message:
            st.error(message)
        st.header("File Management")
        uploaded_files = st.file_uploader(
            "Upload CSV file(s)", type=['csv'], accept_multiple_files=True,
            help="Supports multiple formats:\n"
                 "• Long format: config, tst, obj, x, y\n"
                 "• Wide format: config_id, x1, y1, x2, y2, ..."
        )

        # Browser storage: remember uploads; reuse the saved dataset when nothing is uploaded
        if uploaded_files:
            browser_storage.remember_uploaded(uploaded_files)
            st.session_state.uploader_had_files = True
        elif st.session_state.get('uploader_had_files'):
            # The user removed the files from the uploader: forget the saved copy too
            st.session_state.uploader_had_files = False
            browser_storage.forget_dataset()
        elif browser_storage.has_saved_dataset():
            uploaded_files = browser_storage.restored_files()
            st.caption("Using your saved dataset (stored in this browser only).")
            if st.button("Remove saved dataset", key="btn_remove_saved_dataset"):
                browser_storage.forget_dataset()
                uploaded_files = []
        notice = browser_storage.take_notice()
        if notice:
            st.info(notice)
        if st.button("Reset settings to defaults", key="btn_reset_settings",
                     help="Returns to the settings a dataset opens with and clears the settings saved in this "
                          "browser (the dataset is kept)"):
            browser_storage.reset_settings(PERSISTED_SETTINGS)
            st.session_state.court_type = 'No selection'
            if st.session_state.data is not None:
                apply_opening_baseline(st.session_state.data)

        # Copy settings out of the tool and paste them back in (to reproduce a view exactly)
        import_message = st.session_state.pop('settings_import_message', None)
        if import_message:
            st.success(import_message)
        with st.expander("Copy / import settings"):
            if st.session_state.data is None:
                st.caption("Load a dataset first: settings refer to its configurations and objects.")
            else:
                settings_json = export_settings_json(st.session_state.data)
                st.caption("**Copy:** use the copy icon at the top right of the box below.")
                st.code(settings_json, language="json")
                st.download_button("Download settings (JSON)", settings_json, file_name="samtool_settings.json",
                                   mime="application/json", key="btn_download_settings")
                pasted_settings = st.text_area("**Import:** paste settings here", key="settings_import_text", height=120)
                settings_file = st.file_uploader("…or load a settings file", type=["json"], key="settings_import_file")
                if st.button("Import settings", key="btn_import_settings"):
                    source = settings_file.getvalue().decode("utf-8", errors="replace") if settings_file else pasted_settings
                    imported, errors = parse_settings_import(source, st.session_state.data)
                    if errors:
                        st.error("Settings not imported; your current settings are unchanged.\n\n- " + "\n- ".join(errors))
                    else:
                        for key, value in imported.items():
                            st.session_state[key] = value
                        st.session_state.settings_import_message = f"Imported {len(imported)} settings."
                        st.rerun()

        if simulated and uploaded_files:
            # A simulated run is active: keep it unless a different file is uploaded
            if browser_storage.files_hash([(f.name, f.getvalue()) for f in uploaded_files]) == simulated['observed_fingerprint']:
                uploaded_files = None
            else:
                st.session_state.pop('simulated_dataset', None)
                simulated = None
        elif simulated and uploaded_files is not None and len(uploaded_files) == 0:
            uploaded_files = None
            simulated['observed_fingerprint'] = None      # the observed upload was removed meanwhile

        if uploaded_files is not None and len(uploaded_files) == 0:
            # User cleared the uploader
            if st.session_state.data is not None:
                st.session_state.data = None
                st.session_state.dataset_fingerprint = None
                st.session_state.filename = None
                st.session_state.max_time = 0
                st.session_state.uploaded_filenames = []
                st.session_state.config_sources = []
            df = None
        elif uploaded_files:
            uploaded_names = [file.name for file in uploaded_files]
            combined_frames = []
            for file_idx, file in enumerate(uploaded_files):
                single_df = utils.load_data(file, update_state=False, show_success=False)
                if single_df is not None:
                    # Add file source information but preserve original config_source
                    file_name_base = file.name.rsplit('.', 1)[0]  # Remove .csv extension
                    single_df['file_source'] = file_name_base
                    # Prefix config_source with file name if multiple files to keep them unique
                    if len(uploaded_files) > 1:
                        single_df['config_source'] = file_name_base + "_" + single_df['config_source'].astype(str)
                    # Update config to be unique per file when multiple files
                    if len(uploaded_files) > 1:
                        single_df['config'] = single_df['config'] + (file_idx * 1000)
                        # Update rally_id to be unique across files
                        single_df['rally_id'] = single_df['rally_id'] + (file_idx * 10000)
                    combined_frames.append(single_df.copy())
            if combined_frames:
                df = pd.concat(combined_frames, ignore_index=True)
                st.session_state.data = df
                st.session_state.max_time = df['tst'].max()
                st.session_state.filename = ", ".join(uploaded_names)
                
                # Apply the opening baseline only when another dataset is opened: identified by the
                # contents of all files (a changed file with the same name counts), not on every rerun
                fingerprint = browser_storage.files_hash([(f.name, f.getvalue()) for f in uploaded_files])
                if fingerprint != st.session_state.get('dataset_fingerprint'):
                    st.success(f"Loaded {len(uploaded_names)} file(s): {', '.join(uploaded_names)}")
                    st.session_state.dataset_fingerprint = fingerprint
                    st.session_state.uploaded_filenames = uploaded_names
                    apply_opening_baseline(df)
            else:
                st.error("No valid data found in the uploaded file(s). Please verify the format.")
                df = None
        else:
            df = st.session_state.data
        
        if df is not None:
            # Apply settings restored from the browser (once), before the widgets are created
            browser_storage.apply_pending_settings(persisted_setting_validators(
                sorted(df['config_source'].drop_duplicates().tolist(), key=config_sort_key),
                sorted(df['obj'].unique()),
                (float(df['tst'].min()), float(df['tst'].max()))))
            st.info(f"Current file(s): {st.session_state.filename}")
            
            st.header("Court Type")
            st.checkbox(
                "Show court background",
                **widget_default("show_court_background", False),
                key="show_court_background"
            )
            court_options = COURT_OPTIONS
            court_type = st.radio(
                "Select court type",
                court_options,
                index=court_options.index(st.session_state.court_type) if st.session_state.court_type in court_options else 0
            )
            st.session_state.court_type = court_type
            
            # --- CENTRALIZED SELECTION PANEL ---
            st.header("Data Selection")
            st.markdown("**Manage your selections here** - these selections apply to all analysis methods.")
            
            # Numeric order, so ranges and legends follow Config_1, Config_2, ..., Config_10
            config_sources = sorted(df['config_source'].drop_duplicates().tolist(), key=config_sort_key)
            objects = sorted(df['obj'].unique())

            # One-time sync: On first render with data, ensure widget keys match shared state
            # This prevents the first-interaction flicker by syncing before widgets are created
            if not st.session_state.widgets_synced and st.session_state.data is not None:
                # Sync configs if widget is empty but shared has values
                if not st.session_state.sidebar_configs and st.session_state.shared_selected_configs:
                    st.session_state.sidebar_configs = st.session_state.shared_selected_configs
                # Sync objects if widget is empty but shared has values
                if not st.session_state.sidebar_objects and st.session_state.shared_selected_objects:
                    st.session_state.sidebar_objects = st.session_state.shared_selected_objects
                # Mark as synced so we don't do this again
                st.session_state.widgets_synced = True
                # No rerun needed as we set the state before widget creation
            
            # Configuration selection
            st.subheader("Configurations (Rallies)")
            
            # Add helper buttons for configurations
            col_c1, col_c2 = st.columns(2)
            if col_c1.button("Select All Configs", key="btn_select_all_configs"):
                st.session_state.sidebar_configs = config_sources
                st.rerun()
            if col_c2.button("Deselect All Configs", key="btn_deselect_all_configs"):
                st.session_state.sidebar_configs = []
                st.rerun()
            
            # Range selection for configurations
            with st.expander("Select Range of Configs"):
                st.caption("Select a start and end configuration to select everything in between.")
                rc_col1, rc_col2 = st.columns(2)
                with rc_col1:
                    start_config = st.selectbox("Start Config", config_sources, key="range_start_config")
                with rc_col2:
                    end_config = st.selectbox("End Config", config_sources, index=len(config_sources)-1, key="range_end_config")
                
                if st.button("Select Range", key="btn_select_range_configs"):
                    try:
                        start_idx = config_sources.index(start_config)
                        end_idx = config_sources.index(end_config)
                        
                        # Handle reverse selection
                        if start_idx > end_idx:
                            start_idx, end_idx = end_idx, start_idx
                            
                        range_selection = config_sources[start_idx : end_idx + 1]
                        
                        # Replace the current selection with exactly this range
                        st.session_state.sidebar_configs = list(range_selection)
                        st.rerun()
                    except ValueError:
                        st.error("Invalid range selection")
                
            # Note: Don't use both 'default' and 'key' together - it causes warnings.
            # The key binds to session_state, so we just ensure session_state is initialized.
            selected_configs = st.multiselect(
                "Select configurations to analyse",
                config_sources,
                key="sidebar_configs",
                help="These configurations will be used across all analysis methods"
            )
            # Sync back to shared state, in numeric order whatever the order of selection
            st.session_state.shared_selected_configs = sorted(selected_configs, key=config_sort_key)
            
            # Object selection
            st.subheader("Objects (Players/Entities)")
            
            # Add helper buttons for objects
            col_o1, col_o2 = st.columns(2)
            if col_o1.button("Select All Objects", key="btn_select_all_objects"):
                st.session_state.sidebar_objects = objects
                st.rerun()
            if col_o2.button("Deselect All Objects", key="btn_deselect_all_objects"):
                st.session_state.sidebar_objects = []
                st.rerun()
            
            # Range selection for objects
            with st.expander("Select Range of Objects"):
                st.caption("Select a start and end object to select everything in between.")
                ro_col1, ro_col2 = st.columns(2)
                with ro_col1:
                    start_obj = st.selectbox("Start Object", objects, key="range_start_obj")
                with ro_col2:
                    end_obj = st.selectbox("End Object", objects, index=len(objects)-1, key="range_end_obj")
                
                if st.button("Select Range", key="btn_select_range_objects"):
                    try:
                        start_idx = objects.index(start_obj)
                        end_idx = objects.index(end_obj)
                        
                        if start_idx > end_idx:
                            start_idx, end_idx = end_idx, start_idx
                            
                        range_selection = objects[start_idx : end_idx + 1]
                        
                        # Replace the current selection with exactly this range
                        st.session_state.sidebar_objects = list(range_selection)
                        st.rerun()
                    except ValueError:
                        st.error("Invalid range selection")
                
            # Note: Don't use both 'default' and 'key' together - it causes warnings.
            selected_objects = st.multiselect(
                "Select objects to analyse",
                objects,
                key="sidebar_objects",
                help="These objects will be used across all analysis methods"
            )
            # Sync back to shared state
            st.session_state.shared_selected_objects = selected_objects
            
            # Display current selection summary
            with st.expander("Current Selection Summary", expanded=False):
                st.write(f"**Configurations:** {len(selected_configs)} of {len(config_sources)} selected")
                if selected_configs:
                    st.write(", ".join(map(str, selected_configs)))
                st.write(f"**Objects:** {len(selected_objects)} of {len(objects)} selected")
                if selected_objects:
                    st.write(", ".join(map(str, selected_objects)))
            
            st.divider()
            # --- END CENTRALIZED SELECTION PANEL ---
            
            st.header("Analysis Method")
            analysis_method = st.selectbox(
                "Select method",
                ANALYSIS_METHODS,
                key="analysis_method"
            )
    
    # Save changed settings / dataset in the browser (and restore them once per page load).
    # Done here, before the analysis views are built, so saving never waits for heavy plots.
    browser_storage.sync(PERSISTED_SETTINGS)

    # Main content
    if app_area == "Modelling":
        # Reachable without a dataset; the loaded dataset and analysis choices are kept meanwhile
        modelling_ui.render(use_simulated_for_analysis)
        return
    if simulated:
        st.info(f"You are analysing **simulated** data ({simulated['label']}): cell and tick units, generated by "
                "the model's rules. Results describe the simulated rules, not a real population.")
    if df is None:
        if local_a2_viewer is not None:
            local_a2_viewer.render()
        st.info("Please upload a CSV file to begin.")
        st.markdown("""
        ### Expected CSV Formats
        
        **Format 1: Multiple files (each file = one configuration)**
        
        With header (5 columns):
        ```csv
        constant,timestamp,ID,x,y
        0,0,0,4.79,0.23
        0,1,0,3.76,17.73
        ...
        ```
        
        With header (6 columns, config name optional):
        ```csv
        constant,timestamp,ID,x,y,config_name
        0,0,0,4.79,0.23,Rally1
        0,1,0,3.76,17.73,Rally1
        ...
        ```
        
        Without header (5 or 6 columns):
        ```csv
        0,0,0,64.78,18.53
        0,1,0,54.26,20.68
        ...
        ```
        
        **Format 2: Single file with multiple configurations**
        
        Without header (6 columns with config names):
        ```csv
        0,0,0,4.79,0.23,Rally1
        0,1,0,3.76,17.73,Rally1
        1,0,0,5.12,0.45,Rally2
        1,1,0,4.23,18.12,Rally2
        ...
        ```
        
        Without header (5 columns, auto-named):
        ```csv
        0,0,0,4.79,0.23
        0,1,0,3.76,17.73
        1,0,0,5.12,0.45
        1,1,0,4.23,18.12
        ...
        ```
        
        **Columns:**
        - Column 0: Configuration number (same value in Format 1, different values in Format 2)
        - Column 1: Timestamp
        - Column 2: Object ID
        - Column 3: x coordinate
        - Column 4: y coordinate
        - Column 5 (optional): Configuration name
        
        **Coordinates:**
          - **Football**: 0-110m × 0-72m
          - **Tennis**: 0-10.97m × 0-23.77m
        
        **For heat maps:**
        ```csv
        pass_id,sender_id,receiver_id
        0,13,17
        1,17,18
        ...
        ```
        """)
        return
    
    # Analysis-specific interface
    if analysis_method == "Visual Exploration":
        st.header("Visual Exploration")
        if local_a2_viewer is not None:
            local_a2_viewer.render()
        
        st.info("""
        **Explore your trajectory data visually with interactive plots:**
        - **Static Trajectories:** View complete trajectory paths
        - **Animated Trajectories:** Watch movement over time
        - **Time Point View:** Examine trajectories at specific moments
        - **Average Positions:** Calculate and visualise mean positions
        - **Point size and clustering:** See how point size affects visible groups, compared with hierarchical clustering
        
        **Tip:** Use the sidebar to select which configurations and objects to analyse.
        """)
        render_inspect_panel(df)

        # Use selections from sidebar
        selected_configs = st.session_state.shared_selected_configs
        selected_objects = st.session_state.shared_selected_objects
        
        # Time range
        min_time = df['tst'].min()
        max_time = df['tst'].max()
        
        st.markdown("---")
        st.subheader("Time Range Settings")
        
        col3, col4 = st.columns(2)
        
        with col3:
            start_time = st.number_input(
                "Start time",
                min_value=float(min_time),
                max_value=float(max_time),
                **widget_default("visual_start", float(min_time)),
                step=0.01,
                format="%.2f",
                key="visual_start"
            )
        
        with col4:
            end_time = st.number_input(
                "End time",
                min_value=float(min_time),
                max_value=float(max_time),
                **widget_default("visual_end", float(max_time)),
                step=0.01,
                format="%.2f",
                key="visual_end"
            )
        
        # Aggregation settings
        col5, col6 = st.columns(2)
        
        with col5:
            aggregation_type = st.selectbox(
                "Aggregation type",
                ["none", "mean", "median"],
                key="visual_agg_type"
            )
        
        with col6:
            temporal_resolution = st.number_input(
                "Temporal resolution (s)",
                min_value=0.1,
                **widget_default("visual_temp_res", 1.0),
                step=0.1,
                format="%.2f",
                key="visual_temp_res"
            )
        
        if not selected_configs or not selected_objects:
            st.warning("Please select at least one configuration and one object.")
        else:
            st.markdown("---")
            st.subheader("Visualisation Types")
            
            # Create tabs for different visualization types
            viz_tabs = st.tabs(["Static Trajectories", "Animated Trajectories", "Time Point View", "Average Positions",
                                "Point size and clustering"])
            
            # Determine if we should use container width based on court type
            # Football (horizontal) benefits from full width
            # Tennis (vertical) looks better with fixed width to preserve aspect ratio without huge height
            use_container_width = (court_type == 'Football')
            
            with viz_tabs[0]:
                st.markdown("### Static Trajectory View")
                st.info("Shows complete trajectory paths for selected objects and configurations.")
                
                try:
                    fig = visualize_static(
                        df, selected_configs, selected_objects,
                        start_time, end_time,
                        aggregation_type, temporal_resolution,
                        False, court_type  # translate_to_center set to False
                    )
                    # Use unique key based on selections to force chart refresh on changes
                    # Using string representation of sorted selections for deterministic keys
                    config_str = "_".join(sorted(str(c) for c in selected_configs))
                    obj_str = "_".join(sorted(str(o) for o in selected_objects))
                    chart_key = f"static_traj_{config_str}_{obj_str}"
                    render_interactive_chart(fig, key=chart_key, use_container_width=use_container_width)
                except Exception as e:
                    st.error(f"Error creating static visualisation: {str(e)}")
            
            with viz_tabs[1]:
                st.markdown("### Animated Trajectory View")
                st.info("Watch trajectories evolve over time with smooth animation.")
                
                # Add animation controls in two columns
                anim_col1, anim_col2 = st.columns(2)
                
                with anim_col1:
                    animation_speed = st.slider(
                        "Animation Speed (ms per frame)",
                        min_value=50,
                        max_value=1000,
                        **widget_default("anim_speed", 200),
                        step=50,
                        help="Lower values = faster animation, higher values = slower animation",
                        key="anim_speed"
                    )
                
                with anim_col2:
                    use_interpolation_anim = st.checkbox(
                        "Smooth continuous movement",
                        **widget_default("anim_smooth", False),
                        help="Interpolate between timestamps for smooth continuous motion",
                        key="anim_smooth"
                    )

                    if use_interpolation_anim:
                        interpolation_steps_anim = st.slider(
                            "Interpolation detail",
                            min_value=2,
                            max_value=20,
                            **widget_default("anim_interp_steps", 5),
                            help="Number of intermediate points between timestamps (higher = smoother but slower)",
                            key="anim_interp_steps"
                        )
                    else:
                        interpolation_steps_anim = 5
                
                try:
                    fig = visualize_animated(
                        df, selected_configs, selected_objects,
                        start_time, end_time,
                        aggregation_type, temporal_resolution,
                        court_type,
                        animation_speed,
                        use_interpolation_anim,
                        interpolation_steps_anim
                    )
                except Exception as e:
                    fig = None
                    st.error(f"The animation could not be created: {e}. Try other settings or a smaller selection.")
                    with st.expander("Technical details"):
                        st.exception(e)

                if fig is not None:
                    has_points = any(len(t.x or []) > 0 for frame in fig.frames for t in frame.data)
                    if start_time > end_time:
                        st.warning("Start time is after end time: adjust the time range to see the animation.")
                    elif not fig.frames or not has_points:
                        st.warning("No positions in the selected time range for these configurations and objects.")
                    else:
                        # Key on everything that changes the figure, so a changed animation is mounted as a
                        # new chart instead of being patched in place (Plotly does not reliably patch frames)
                        config_str = "_".join(sorted(str(c) for c in selected_configs))
                        obj_str = "_".join(sorted(str(o) for o in selected_objects))
                        settings_str = (f"{start_time}_{end_time}_{aggregation_type}_{temporal_resolution}_{court_type}_"
                                        f"{animation_speed}_{use_interpolation_anim}_{interpolation_steps_anim}")
                        chart_key = f"animated_traj_{config_str}_{obj_str}_{settings_str}"
                        try:
                            render_interactive_chart(fig, key=chart_key, use_container_width=use_container_width)
                        except Exception as e:
                            st.error(f"The animation could not be displayed: {e}. Reload the page or reduce the selection.")
                            with st.expander("Technical details"):
                                st.exception(e)
            
            with viz_tabs[2]:
                st.markdown("### Time Point View")
                st.info("Examine trajectories up to a specific point in time.")
                
                # Add time control and interpolation option
                time_col1, time_col2 = st.columns([3, 1])
                
                with time_col1:
                    if float(start_time) < float(end_time):
                        current_time = st.slider(
                            "Select time point",
                            min_value=float(start_time),
                            max_value=float(end_time),
                            value=float((start_time + end_time) / 2),
                            key="visual_current_time"
                        )
                    else:
                        # A slider needs two different ends: show the single time point instead
                        current_time = float(start_time)
                        st.caption(f"Only one time point in the selected range: {current_time:g}.")
                
                with time_col2:
                    use_interpolation_time = st.checkbox(
                        "Smooth movement",
                        value=False,
                        key="time_interpolation",
                        help="Interpolate for smooth continuous motion"
                    )
                    
                    if use_interpolation_time:
                        interpolation_steps_time = st.slider(
                            "Detail level",
                            min_value=2,
                            max_value=20,
                            value=5,
                            key="time_interp_steps",
                            help="Higher values = smoother motion but more computation"
                        )
                    else:
                        interpolation_steps_time = 5
                
                try:
                    fig = visualize_at_time(
                        df, selected_configs, selected_objects,
                        current_time, start_time,
                        aggregation_type, temporal_resolution,
                        court_type,
                        use_interpolation_time,
                        interpolation_steps_time
                    )
                    # Use unique key based on selections to force chart refresh on changes
                    config_str = "_".join(sorted(str(c) for c in selected_configs))
                    obj_str = "_".join(sorted(str(o) for o in selected_objects))
                    chart_key = f"time_point_{config_str}_{obj_str}"
                    render_interactive_chart(fig, key=chart_key, use_container_width=use_container_width)
                except Exception as e:
                    st.error(f"Error creating time point visualisation: {str(e)}")
            
            with viz_tabs[3]:
                st.markdown("### Average Position View")
                st.info("Calculate and visualise the mean position for each object across the selected time range.")
                
                try:
                    fig = visualize_average_position(
                        df, selected_configs, selected_objects,
                        start_time, end_time,
                        court_type
                    )
                    # Use unique key based on selections to force chart refresh on changes
                    config_str = "_".join(sorted(str(c) for c in selected_configs))
                    obj_str = "_".join(sorted(str(o) for o in selected_objects))
                    chart_key = f"avg_pos_{config_str}_{obj_str}"
                    render_interactive_chart(fig, key=chart_key, use_container_width=use_container_width)
                except Exception as e:
                    st.error(f"Error creating average position visualisation: {str(e)}")

            with viz_tabs[4]:
                render_point_size_clustering(df, selected_configs, selected_objects,
                                             start_time, end_time, court_type)
    
    elif analysis_method == "2SA Method":
        st.header("2SA Method - Two-Step Spatial Alignment")
        
        st.info("""
        **2SA (Two-Step Spatial Alignment) Method:**
        
        This method aligns trajectories to a common reference point, allowing you to compare 
        movement patterns independently of their absolute spatial location.
        
        **Key Feature:** Trajectories are translated so they all start at the centre of the court,
        making it easier to identify similar movement patterns.
        
        **Use Cases:**
        - Compare player movements from different starting positions
        - Identify common tactical patterns
        - Analyse relative movement independent of field position
        """)
        
        # Get available configurations and objects
        config_sources = df['config_source'].drop_duplicates().tolist()
        objects = sorted(df['obj'].unique())
        
        # Synchronize widget state from shared state
        valid_configs = [c for c in st.session_state.shared_selected_configs if c in config_sources]
        valid_objects = [o for o in st.session_state.shared_selected_objects if o in objects]
        
        # Initialize widget state ONLY if it doesn't exist
        if '2sa_configs' not in st.session_state:
            if valid_configs:
                st.session_state['2sa_configs'] = valid_configs
            else:
                st.session_state['2sa_configs'] = config_sources
            
        if '2sa_objects' not in st.session_state:
            if valid_objects:
                st.session_state['2sa_objects'] = valid_objects
            else:
                st.session_state['2sa_objects'] = objects[:min(5, len(objects))]
        
        # Time range
        min_time = df['tst'].min()
        max_time = df['tst'].max()
        
        st.markdown("---")
        st.subheader("Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_configs = st.multiselect(
                "Select configuration(s)",
                config_sources,
                key="2sa_configs"
            )
            # Update shared state after user changes selection
            st.session_state.shared_selected_configs = selected_configs
        
        with col2:
            selected_objects = st.multiselect(
                "Select object(s)",
                objects,
                key="2sa_objects"
            )
            # Update shared state after user changes selection
            st.session_state.shared_selected_objects = selected_objects
        
        init_time_range("2sa_start", "2sa_end", min_time, max_time)
        col3, col4 = st.columns(2)
        
        with col3:
            start_time = st.number_input(
                "Start time",
                min_value=float(min_time),
                max_value=float(max_time),
                step=0.01,
                format="%.2f",
                key="2sa_start"
            )
        
        with col4:
            end_time = st.number_input(
                "End time",
                min_value=float(min_time),
                max_value=float(max_time),
                step=0.01,
                format="%.2f",
                key="2sa_end"
            )
        if not time_range_valid(start_time, end_time):
            st.stop()
        
        # Aggregation settings
        col5, col6 = st.columns(2)
        
        with col5:
            aggregation_type = st.selectbox(
                "Aggregation type",
                ["none", "mean", "median"],
                key="2sa_agg_type"
            )
        
        with col6:
            temporal_resolution = st.number_input(
                "Temporal resolution (s)",
                min_value=0.1,
                value=1.0,
                step=0.1,
                format="%.2f",
                key="2sa_temp_res"
            )
        
        if not selected_configs or not selected_objects:
            st.warning("Please select at least one configuration and one object.")
        else:
            st.markdown("---")
            st.subheader("Aligned Trajectories")
            
            # Create comparison tabs
            alignment_tabs = st.tabs(["Aligned View", "Original View", "Side-by-Side Comparison"])
            
            # Determine if we should use container width based on court type
            use_container_width = (court_type == 'Football')
            
            with alignment_tabs[0]:
                st.markdown("### Center-Aligned Trajectories")
                st.info("All trajectories translated to start at the court centre. This view highlights movement patterns.")
                
                try:
                    fig = visualize_static(
                        df, selected_configs, selected_objects,
                        start_time, end_time,
                        aggregation_type, temporal_resolution,
                        translate_to_center=True,  # 2SA mode ON
                        court_type=court_type
                    )
                    config_str = "_".join(sorted(str(c) for c in selected_configs))
                    obj_str = "_".join(sorted(str(o) for o in selected_objects))
                    chart_key = f"2sa_aligned_{config_str}_{obj_str}"
                    render_interactive_chart(fig, key=chart_key, use_container_width=use_container_width)
                except Exception as e:
                    st.error(f"Error creating aligned visualisation: {str(e)}")
            
            with alignment_tabs[1]:
                st.markdown("### Original Trajectories")
                st.info("Trajectories shown in their actual spatial positions.")
                
                try:
                    fig = visualize_static(
                        df, selected_configs, selected_objects,
                        start_time, end_time,
                        aggregation_type, temporal_resolution,
                        translate_to_center=False,  # 2SA mode OFF
                        court_type=court_type
                    )
                    config_str = "_".join(sorted(str(c) for c in selected_configs))
                    obj_str = "_".join(sorted(str(o) for o in selected_objects))
                    chart_key = f"2sa_original_{config_str}_{obj_str}"
                    render_interactive_chart(fig, key=chart_key, use_container_width=use_container_width)
                except Exception as e:
                    st.error(f"Error creating original visualisation: {str(e)}")
            
            with alignment_tabs[2]:
                st.markdown("### Side-by-Side Comparison")
                st.info("Compare aligned vs. original trajectories.")
                
                col_left, col_right = st.columns(2)
                
                with col_left:
                    st.markdown("**Center-Aligned**")
                    try:
                        fig_aligned = visualize_static(
                            df, selected_configs, selected_objects,
                            start_time, end_time,
                            aggregation_type, temporal_resolution,
                            translate_to_center=True,
                            court_type=court_type
                        )
                        # Make figure smaller for side-by-side
                        fig_aligned.update_layout(height=400)
                        config_str = "_".join(sorted(str(c) for c in selected_configs))
                        obj_str = "_".join(sorted(str(o) for o in selected_objects))
                        chart_key = f"2sa_sbs_aligned_{config_str}_{obj_str}"
                        render_interactive_chart(fig_aligned, key=chart_key, use_container_width=use_container_width)
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                
                with col_right:
                    st.markdown("**Original Position**")
                    try:
                        fig_original = visualize_static(
                            df, selected_configs, selected_objects,
                            start_time, end_time,
                            aggregation_type, temporal_resolution,
                            translate_to_center=False,
                            court_type=court_type
                        )
                        # Make figure smaller for side-by-side
                        fig_original.update_layout(height=400)
                        config_str = "_".join(sorted(str(c) for c in selected_configs))
                        obj_str = "_".join(sorted(str(o) for o in selected_objects))
                        chart_key = f"2sa_sbs_original_{config_str}_{obj_str}"
                        render_interactive_chart(fig_original, key=chart_key, use_container_width=use_container_width)
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            
            st.markdown("---")
            st.success("2SA analysis complete! Use the tabs above to compare aligned and original trajectories.")
    
    elif analysis_method == "Association Rules":
        # Call the modular association rules function
        association_rules.render_association_rules_section(
            data=st.session_state.data,
            selected_configs=st.session_state.shared_selected_configs,
            selected_objects=st.session_state.shared_selected_objects,
            create_spatial_grid_func=sequence_analysis.create_spatial_grid
        )
    
    elif analysis_method == "Sequence Analysis":
        st.header("Sequence Analysis")
        
        sequence_encoding = st.radio(
            "Sequence encoding",
            ["Spatial zones", "Movement steps (L/H)"],
            horizontal=True, key="seq_encoding",
            help="Spatial zones: one letter per grid zone visited. Movement steps: one token per step between "
                 "consecutive positions, L for a displacement below the threshold and H for at least the threshold.")
        if sequence_encoding == "Movement steps (L/H)":
            render_step_sequences(df)
            st.stop()   # the remainder of this section is the zone-based workflow
        
        st.info("""
        **Translate trajectories to symbolic sequences for pattern mining and comparison:**
        - **Spatial Discretization:** Divide court into zones (A, B, C, ...)
        - **Sequence Comparison:** Edit distances and alignment (global/local)
        - **Pattern Discovery:** Find common sub-patterns across rallies
        """)
        
        # Show preview of grid concept
        with st.expander("How does spatial discretization work?", expanded=False):
            st.markdown("""
            **Spatial discretization converts continuous coordinates into discrete zone labels:**
            
            1. The court is divided into a grid of M×N zones
            2. Each zone gets a letter label (A, B, C, ...) assigned left-to-right, top-to-bottom
            3. Every trajectory point (x, y) is mapped to its zone
            4. The sequence of zones visited becomes a symbolic string
            
            **Example with 3×5 grid (15 zones):**
            - Trajectory: (2.1, 1.3) → (5.4, 2.8) → (11.2, 5.1) → ...
            - Zone mapping: A → B → H → ...
            - Compressed sequence: A B H ...
            
            **Adjust the grid resolution below** to change the granularity of spatial encoding.
            Finer grids capture more spatial detail, while coarser grids provide a more abstract representation.
            """)
        
        selected_configs = st.session_state.shared_selected_configs
        selected_objects = st.session_state.shared_selected_objects

        st.markdown("---")
        st.subheader("Sequence Configuration")

        window = sequence_analysis.time_window_inputs(st, df, "seq_start", "seq_end")
        if window is None:
            st.stop()
        start_time, end_time = window
        seq_positions = sequence_analysis.select_window(df, selected_configs, selected_objects, start_time, end_time)
        st.caption(sequence_analysis.time_window_text(start_time, end_time, seq_positions))
        if seq_positions.empty:
            st.warning("No positions for the selected configurations and objects in this time window.")
            st.stop()

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Grid Resolution**")
            sports_grid = st.session_state.court_type in sequence_analysis.SPORTS_COURTS
            grid_rows = st.slider("Grid rows", 2, 10, **widget_default("seq_grid_rows", 3), key="seq_grid_rows",
                                 help="Rows for the court area (buffer zones added automatically)" if sports_grid
                                 else "Rows over the grid bounds")
            grid_cols = st.slider("Grid columns", 2, 10, **widget_default("seq_grid_cols", 5), key="seq_grid_cols",
                                 help="Columns for the court area (buffer zones added automatically)" if sports_grid
                                 else "Columns over the grid bounds")
            grid_info, _ = sequence_analysis.zone_grid_controls(st, st.session_state.court_type, seq_positions,
                                                               "seq", grid_rows, grid_cols)
            if grid_info is None:
                st.stop()

        # Spatial Grid Visualization - show immediately so users can see the effect of their grid choices
        st.markdown("---")
        st.subheader("Spatial Grid Visualisation")
        st.caption(sequence_analysis.grid_description(grid_info))
        n_outside = sequence_analysis.outside_grid_count(seq_positions, grid_info)
        if n_outside:
            st.warning(f"{n_outside} of {len(seq_positions)} positions lie outside the explicit bounds and get no zone.")

        st.info("""
        **Understanding the Grid:**
        - With a court or pitch selected, light grey buffer zones extend beyond its boundaries to capture out-of-bounds positions
        - Without one, the zones cover the data extent (or the explicit bounds) of the selected positions
        - All zones are labelled **A1, B1, ...** (row by row from bottom to top, filling each row left to right)
        - Each trajectory position is mapped to the zone it falls in
        """)

        fig_grid = sequence_analysis.draw_zone_grid(create_pitch_figure(st.session_state.court_type), grid_info)
        fig_grid.add_trace(go.Scatter(x=seq_positions['x'], y=seq_positions['y'], mode='markers', name='Positions',
                                      marker=dict(size=5, color='rgba(30, 30, 30, 0.6)'), hoverinfo='skip'))
        fig_grid.update_layout(height=700)
        render_interactive_chart(fig_grid)

        with col2:
            st.write("**Compression**")
            compress_runs = st.checkbox(
                "Run-length compression",
                **widget_default("seq_compress", True),
                help="AAABBB → AB",
                key="seq_compress"
            )
            
            sequence_type = st.radio(
                "Sequence type",
                ["Per-entity", "Multi-entity"],
                key="seq_type"
            )
            
            # Add detailed explanation in an expander
            with st.expander("Sequence Type Explanation"):
                st.markdown("""
                **Per-entity (individual sequences)**
                - Each player/object gets their own separate sequence
                - Ideal for: individual movement patterns, player-specific analyses
                - Example: 
                  - Player 1: `A1 → B2 → C3 → D4`
                  - Player 2: `E5 → F4 → G3 → D2`
                
                **Multi-entity (combined sequences)**
                - Combines all objects per timestamp into one token
                - Shows interactions and joint positions
                - Calculation: At each moment, the zones of all active objects are merged
                - Example at timestamp t=1: 
                  - Player 1 in zone B2, Player 2 in zone D4 → Token: `B2;D4`
                - Use for: teamwork analysis, position combinations, joint patterns
                
                **Tip**: Start with Per-entity for individual analyses, use Multi-entity to discover interactions.
                """)
        
        st.markdown("---")

        if not selected_configs:
            st.warning("Please select at least one configuration.")
        elif not selected_objects:
            st.warning("Please select at least one object.")
        else:
            # Build sequences (grid and time window as shown above)
            st.markdown("---")
            st.subheader("Generated Sequences")
            
            sequences_data = []
            
            # Store both the list (for processing) and string (for display)
            raw_sequences = []  # Store list form
            
            if sequence_type == "Per-entity":
                # Build per-entity sequences (event-based: one token per data point)
                for config in selected_configs:
                    for obj_id in selected_objects:
                        seq = sequence_analysis.build_event_based_sequence(
                            df, config, obj_id, start_time, end_time,
                            grid_info, compress=compress_runs
                        )
                        
                        if seq:
                            raw_sequences.append(seq)  # Store list
                            sequences_data.append({
                                'ID': f"{config}-Obj{obj_id}",
                                'Config': config,
                                'Object': obj_id,
                                'Sequence': '-'.join(seq),  # Display with delimiter
                                'Length': len(seq)
                            })
            else:
                # Multi-entity sequences (event-based)
                for config in selected_configs:
                    seq = sequence_analysis.build_multi_entity_sequence(
                        df, config, selected_objects, start_time, end_time,
                        grid_info, compress=compress_runs
                    )
                    if seq:
                        raw_sequences.append(seq)  # Store list
                        sequences_data.append({
                            'ID': config,
                            'Config': config,
                            'Object': 'Multi',
                            'Sequence': '; '.join(seq),  # Display with delimiter (multi-entity uses semicolons)
                            'Length': len(seq)
                        })
            
            if not sequences_data:
                st.warning("No sequences generated. Check your data and time range.")
            else:
                # Display sequences
                seq_df = pd.DataFrame(sequences_data)
                st.dataframe(seq_df, use_container_width=True, height=300)
                
                # Export sequences
                csv_export = seq_df.to_csv(index=False)
                st.download_button(
                    "Download sequences as CSV",
                    csv_export,
                    f"sequences_{grid_rows}x{grid_cols}.csv",
                    "text/csv"
                )
                
                # Trajectory Visualization on Tennis Court
                st.markdown("---")
                st.subheader("Trajectory Visualisation on the Zone Grid")
                st.markdown("See the actual movement patterns of the trajectories used to generate sequences")
                
                # Let user select which trajectories to visualize
                viz_mode = st.radio(
                    "Visualisation mode:",
                    ["Show All", "Select Specific"],
                    horizontal=True,
                    key="seq_viz_mode"
                )
                
                trajectories_to_plot = []
                colors_list = []
                labels_list = []
                
                # Color palette for different trajectories
                color_palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                                '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
                
                if viz_mode == "Show All":
                    max_trajs_value = min(20, len(seq_df))
                    default_trajs = min(10, len(seq_df))
                    
                    if max_trajs_value > 1:
                        max_trajs = st.slider("Max trajectories to show:", 1, max_trajs_value, default_trajs, key="seq_max_trajs")
                    else:
                        max_trajs = 1
                        st.info("Only 1 trajectory available to show.")
                    
                    for idx, row in seq_df.head(max_trajs).iterrows():
                        config_source = row['Config']
                        obj_id = row['Object']
                        
                        if obj_id != 'Multi':  # Skip multi-entity sequences
                            # Convert obj_id to int if it's stored as string
                            if isinstance(obj_id, str) and obj_id.isdigit():
                                obj_id = int(obj_id)
                            
                            # Get trajectory data - ensure config_source matches
                            traj_data = df[
                                (df['config_source'] == str(config_source)) &
                                (df['obj'] == obj_id) &
                                (df['tst'] >= start_time) &
                                (df['tst'] <= end_time)
                            ].copy()
                            
                            if not traj_data.empty and 'tst' in traj_data.columns:
                                traj_data = traj_data.sort_values('tst')
                                trajectories_to_plot.append(traj_data)
                                colors_list.append(color_palette[idx % len(color_palette)])
                                labels_list.append(f"{row['ID']} ({row['Sequence'][:30]}...)")
                
                else:  # Select Specific
                    # Filter out multi-entity sequences for selection
                    selectable_seqs = seq_df[seq_df['Object'] != 'Multi']
                    
                    if len(selectable_seqs) > 0:
                        selected_ids = st.multiselect(
                            "Select sequences to visualise:",
                            selectable_seqs['ID'].tolist(),
                            default=selectable_seqs['ID'].tolist()[:min(5, len(selectable_seqs))],
                            key="seq_selected_ids"
                        )
                        
                        for idx, traj_id in enumerate(selected_ids):
                            row = seq_df[seq_df['ID'] == traj_id].iloc[0]
                            config_source = row['Config']
                            obj_id = row['Object']
                            
                            # Convert obj_id to int if it's stored as string
                            if isinstance(obj_id, str) and obj_id.isdigit():
                                obj_id = int(obj_id)
                            
                            # Get trajectory data - ensure config_source matches
                            traj_data = df[
                                (df['config_source'] == str(config_source)) &
                                (df['obj'] == obj_id) &
                                (df['tst'] >= start_time) &
                                (df['tst'] <= end_time)
                            ].copy()
                            
                            if not traj_data.empty and 'tst' in traj_data.columns:
                                traj_data = traj_data.sort_values('tst')
                                trajectories_to_plot.append(traj_data)
                                colors_list.append(color_palette[idx % len(color_palette)])
                                labels_list.append(f"{row['ID']} ({row['Sequence'][:30]}...)")
                    else:
                        st.info("No per-entity sequences available for visualisation (only multi-entity sequences)")
                
                # Plot trajectories on tennis court
                if trajectories_to_plot:
                    fig_court = sequence_analysis.draw_zone_grid(create_pitch_figure(st.session_state.court_type),
                                                                 grid_info)

                    # Add each trajectory
                    for traj_data, color, label in zip(trajectories_to_plot, colors_list, labels_list):
                        # Add trajectory line
                        fig_court.add_trace(go.Scatter(
                            x=traj_data['x'],
                            y=traj_data['y'],
                            mode='lines+markers',
                            name=label,
                            line=dict(color=color, width=2),
                            marker=dict(size=4, color=color),
                            legendgroup=label,
                            hovertemplate=f'<b>{label}</b><br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<extra></extra>'
                        ))
                        
                        # Mark start and end
                        fig_court.add_trace(go.Scatter(
                            x=[traj_data['x'].iloc[0]],
                            y=[traj_data['y'].iloc[0]],
                            mode='markers',
                            name=f'{label} (start)',
                            marker=dict(size=12, color=color, symbol='circle', line=dict(width=2, color='white')),
                            legendgroup=label,
                            showlegend=False,
                            hovertemplate=f'<b>{label} START</b><extra></extra>'
                        ))
                        
                        fig_court.add_trace(go.Scatter(
                            x=[traj_data['x'].iloc[-1]],
                            y=[traj_data['y'].iloc[-1]],
                            mode='markers',
                            name=f'{label} (end)',
                            marker=dict(size=12, color=color, symbol='square', line=dict(width=2, color='white')),
                            legendgroup=label,
                            showlegend=False,
                            hovertemplate=f'<b>{label} END</b><extra></extra>'
                        ))
                    
                    fig_court.update_layout(
                        title="Trajectories on the zone grid (Sequence Analysis)",
                        height=600,
                        showlegend=True,
                        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
                    )
                    
                    # Determine if we should use container width based on court type
                    use_container_width = (st.session_state.court_type == 'Football')
                    render_interactive_chart(fig_court, "Trajectories used to generate sequences", use_container_width=use_container_width)
                    
                    st.caption("""
                    **Legend**: Each colour represents a different trajectory | 
                    ● Circle = Start | ■ Square = End | 
                    Hover over points to see details
                    """)
                else:
                    st.info("No trajectories selected for visualisation")
                
                # Create tabs for analysis
                st.markdown("---")
                seq_tab1, seq_tab2, seq_tab3 = st.tabs([
                    "Distance Matrix",
                    "Pairwise Alignment",
                    "N-gram Patterns"
                ])
                
                with seq_tab1:
                    st.subheader("Distance Matrix & Clustering")
                    
                    st.write("**Distance Metric**")
                    dist_method = st.radio(
                        "Select metric",
                        ["Levenshtein (edit distance)", "Normalised Levenshtein"],
                        key="seq_dist_method"
                    )
                    
                    # Compute distance matrix using raw sequences (lists)
                    method = 'levenshtein' if 'edit' in dist_method else 'normalized_levenshtein'
                    dist_matrix = sequence_analysis.compute_sequence_distance_matrix(raw_sequences, method=method)
                    
                    # Display matrix
                    fig_dist = go.Figure(data=go.Heatmap(
                        z=dist_matrix,
                        x=seq_df['ID'],
                        y=seq_df['ID'],
                        colorscale='Reds',
                        text=np.round(dist_matrix, 2),
                        texttemplate='%{text}',
                        textfont={"size": 10},
                        hovertemplate='%{y} → %{x}<br>Distance: %{z:.2f}<extra></extra>'
                    ))
                    
                    fig_dist.update_layout(
                        title=f"Sequence Distance Matrix ({dist_method})",
                        xaxis_title="Sequence",
                        yaxis_title="Sequence",
                        height=500
                    )
                    
                    render_interactive_chart(fig_dist, "Darker red = more different sequences")
                    
                    # Clustering
                    if len(raw_sequences) >= 2:
                        st.markdown('---')
                        
                        # ========================================
                        # Hierarchical Clustering - Dendrogram & Cluster Assignment
                        # ========================================
                        st.subheader("Hierarchical Clustering - Dendrogram & Cluster Assignment")
                        
                        st.info("""
                        **Dendrogram Visualisation**: Shows the hierarchical structure of sequence clustering.
                        - Each leaf represents a sequence
                        - Height indicates dissimilarity between merged clusters
                        - Use the slider to cut the dendrogram at different heights (select number of clusters)
                        """)
                        
                        # Create linkage matrix for hierarchical clustering
                        # Convert square distance matrix to condensed form
                        from scipy.spatial.distance import squareform
                        condensed_dist = squareform(dist_matrix, checks=False)
                        linkage_matrix = linkage(condensed_dist, method='ward')
                        
                        # Create dendrogram visualization
                        st.markdown("#### Dendrogram")
                        
                        # Use scipy to create dendrogram data
                        from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
                        dendro_data = scipy_dendrogram(
                            linkage_matrix,
                            labels=[f"S{sid}" for sid in seq_df['ID']],
                            no_plot=True
                        )
                        
                        # Create plotly dendrogram
                        icoord = np.array(dendro_data['icoord'])
                        dcoord = np.array(dendro_data['dcoord'])
                        colors = dendro_data['color_list']
                        labels = dendro_data['ivl']
                        
                        # Convert matplotlib color codes to Plotly-compatible colors
                        color_map = {
                            'C0': '#1f77b4', 'C1': '#ff7f0e', 'C2': '#2ca02c', 'C3': '#d62728',
                            'C4': '#9467bd', 'C5': '#8c564b', 'C6': '#e377c2', 'C7': '#7f7f7f',
                            'C8': '#bcbd22', 'C9': '#17becf', 'b': 'blue', 'g': 'green',
                            'r': 'red', 'c': 'cyan', 'm': 'magenta', 'y': 'yellow', 'k': 'black'
                        }
                        plotly_colors = [color_map.get(c, c) for c in colors]
                        
                        fig_dendro = go.Figure()
                        
                        # Add dendrogram lines
                        for i, (xi, yi) in enumerate(zip(icoord, dcoord)):
                            fig_dendro.add_trace(go.Scatter(
                                x=xi,
                                y=yi,
                                mode='lines',
                                line=dict(color=plotly_colors[i], width=2),
                                hoverinfo='skip',
                                showlegend=False
                            ))
                        
                        # Add labels at bottom
                        n_leaves = len(labels)
                        x_positions = [5 + i * 10 for i in range(n_leaves)]
                        
                        fig_dendro.update_layout(
                            title="Hierarchical Clustering Dendrogram (Ward Linkage)",
                            xaxis=dict(
                                title="Sequence",
                                tickmode='array',
                                tickvals=x_positions,
                                ticktext=labels,
                                tickangle=-45
                            ),
                            yaxis=dict(title="Distance"),
                            height=500,
                            hovermode='closest',
                            plot_bgcolor='white',
                            showlegend=False
                        )
                        
                        st.plotly_chart(fig_dendro, use_container_width=True)
                        
                        st.markdown("---")
                        st.markdown("#### Cluster Assignment")
                        
                        # Cluster selection controls
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            # Number of clusters slider
                            n_sequences = len(raw_sequences)
                            max_clusters = min(10, n_sequences - 1)
                            
                            if max_clusters > 2:
                                n_clusters = st.slider(
                                    "Number of clusters",
                                    min_value=2,
                                    max_value=max_clusters,
                                    value=min(3, max_clusters),
                                    help="Slide to select how many clusters to create",
                                    key="seq_clusters"
                                )
                            else:
                                n_clusters = 2
                                st.info(f"Using {n_clusters} clusters (only {n_sequences} sequences available)")
                        
                        with col2:
                            # Auto-detect optimal clusters button
                            if st.button("Auto-detect Optimal Clusters", help="Use elbow method to recommend optimal number of clusters.", key="seq_auto_clusters"):
                                with st.spinner("Detecting optimal number of clusters..."):
                                    optimal_k, plot_data = clustering.detect_optimal_clusters(dist_matrix, return_plot_data=True)
                                    if optimal_k is not None:
                                        st.success(f"Recommended number of clusters: **{optimal_k}**")
                                        
                                        # Display elbow plot
                                        fig = make_subplots(rows=1, cols=1, specs=[[{"secondary_y": True}]])
                                        
                                        fig.add_trace(go.Scatter(x=plot_data["k_values"], y=plot_data["inertias"], mode="lines+markers",
                                            name="Within-cluster dissimilarity", line=dict(color="blue", width=2), marker=dict(size=8)), secondary_y=False)
                                        
                                        fig.add_trace(go.Scatter(x=plot_data["k_values"], y=plot_data["silhouette_scores"],
                                            mode="lines+markers", name="Silhouette Score", line=dict(color="green", width=2),
                                            marker=dict(size=8)), secondary_y=True)
                                        
                                        fig.add_vline(x=optimal_k, line=dict(color="red", width=2, dash="dash"),
                                            annotation_text=f"Suggested k={optimal_k}", annotation_position="top")
                                        
                                        fig.update_xaxes(title_text="Number of Clusters (k)")
                                        fig.update_yaxes(title_text="Within-cluster dissimilarity", secondary_y=False)
                                        fig.update_yaxes(title_text="Silhouette Score", secondary_y=True)
                                        fig.update_layout(title="Elbow Plot", hovermode="x unified", height=400)
                                        
                                        st.plotly_chart(fig, use_container_width=True)
                                    else:
                                        st.warning("Could not automatically detect optimal clusters. Please select manually.")
                        
                        # Assign clusters based on selected number
                        from scipy.cluster.hierarchy import fcluster
                        cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
                        
                        # Display cluster assignment summary
                        st.markdown(f"**Cluster Assignment Summary** ({n_clusters} clusters)")
                        
                        # Create a dataframe showing cluster assignments
                        seq_df_clustered = seq_df.copy()
                        seq_df_clustered['Cluster'] = cluster_labels
                        
                        # Count sequences per cluster
                        cluster_counts = seq_df_clustered['Cluster'].value_counts().sort_index()
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("**Sequences per Cluster:**")
                            for cluster_id in sorted(cluster_counts.index):
                                count = cluster_counts[cluster_id]
                                st.write(f"• Cluster {cluster_id}: **{count}** sequences")
                        
                        with col2:
                            # Show cluster assignments table
                            st.markdown("**Cluster Assignments:**")
                            st.dataframe(
                                seq_df_clustered[['ID', 'Cluster', 'Length']].sort_values('Cluster'),
                                height=min(300, len(seq_df_clustered) * 35 + 38),
                                use_container_width=True
                            )
                        
                        # Cluster statistics
                        st.markdown("**Cluster Statistics**")
                        cluster_stats = seq_df_clustered.groupby('Cluster').agg({
                            'ID': 'count',
                            'Length': ['mean', 'std']
                        }).round(2)
                        cluster_stats.columns = ['Count', 'Avg Length', 'Std Length']
                        st.dataframe(cluster_stats, use_container_width=True)
                        
                        st.markdown('---')
                        st.success(f"Successfully assigned {n_sequences} sequences into {n_clusters} clusters using Ward linkage!")
                        
                        # ===========================
                        # TRAJECTORY VISUALIZATION BY CLUSTER
                        # ===========================
                        st.markdown("---")
                        st.markdown("### Trajectories Coloured by Cluster")
                        
                        st.info("""
                        **Cluster Visualisation**: View trajectories on the court, coloured by their cluster assignment.
                        This helps you understand which trajectories are grouped together spatially.
                        """)
                        
                        # Create visualization of trajectories colored by cluster
                        fig_clusters = create_pitch_figure(st.session_state.court_type)
                        
                        # Define color palette for clusters
                        import plotly.express as px
                        cluster_colors = px.colors.qualitative.Set3[:n_clusters] if n_clusters <= len(px.colors.qualitative.Set3) else \
                                        px.colors.sample_colorscale("rainbow", [i/(n_clusters-1) for i in range(n_clusters)])
                        
                        # Plot trajectories grouped by cluster
                        for cluster_id in sorted(seq_df_clustered['Cluster'].unique()):
                            cluster_seqs = seq_df_clustered[seq_df_clustered['Cluster'] == cluster_id]
                            color = cluster_colors[cluster_id - 1]  # cluster_id starts at 1
                            
                            for idx, row in cluster_seqs.iterrows():
                                config_source = row['Config']
                                obj_id = row['Object']
                                
                                # Skip multi-entity sequences
                                if obj_id == 'Multi':
                                    continue
                                
                                # Convert obj_id to int if it's stored as string
                                if isinstance(obj_id, str) and obj_id.isdigit():
                                    obj_id = int(obj_id)
                                
                                # Get trajectory data
                                traj_data = df[
                                    (df['config_source'] == str(config_source)) &
                                    (df['obj'] == obj_id) &
                                    (df['tst'] >= start_time) &
                                    (df['tst'] <= end_time)
                                ].copy()
                                
                                if not traj_data.empty and 'tst' in traj_data.columns:
                                    traj_data = traj_data.sort_values('tst')
                                    
                                    # Add trajectory line
                                    fig_clusters.add_trace(go.Scatter(
                                        x=traj_data['x'],
                                        y=traj_data['y'],
                                        mode='lines',
                                        name=f"Cluster {cluster_id}",
                                        line=dict(color=color, width=2),
                                        legendgroup=f"cluster_{cluster_id}",
                                        showlegend=bool(idx == cluster_seqs.index[0]),  # Only show legend for first trajectory in cluster
                                        hovertemplate=f'<b>Cluster {cluster_id} - Seq {row["ID"]}</b><br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<extra></extra>'
                                    ))
                                    
                                    # Mark start point
                                    fig_clusters.add_trace(go.Scatter(
                                        x=[traj_data['x'].iloc[0]],
                                        y=[traj_data['y'].iloc[0]],
                                        mode='markers',
                                        marker=dict(size=8, color=color, symbol='circle', line=dict(width=1, color='white')),
                                        legendgroup=f"cluster_{cluster_id}",
                                        showlegend=False,
                                        hovertemplate=f'<b>Cluster {cluster_id} - Seq {row["ID"]} START</b><extra></extra>'
                                    ))
                                    
                                    # Mark end point
                                    fig_clusters.add_trace(go.Scatter(
                                        x=[traj_data['x'].iloc[-1]],
                                        y=[traj_data['y'].iloc[-1]],
                                        mode='markers',
                                        marker=dict(size=8, color=color, symbol='square', line=dict(width=1, color='white')),
                                        legendgroup=f"cluster_{cluster_id}",
                                        showlegend=False,
                                        hovertemplate=f'<b>Cluster {cluster_id} - Seq {row["ID"]} END</b><extra></extra>'
                                    ))
                        
                        fig_clusters.update_layout(
                            title=f"Trajectories Grouped by Cluster ({n_clusters} clusters)",
                            height=600,
                            showlegend=True,
                            legend=dict(
                                yanchor="top", 
                                y=0.99, 
                                xanchor="left", 
                                x=0.01,
                                title="Clusters"
                            )
                        )
                        
                        # Determine if we should use container width based on court type
                        use_container_width = (st.session_state.court_type == 'Football')
                        render_interactive_chart(fig_clusters, "Trajectories coloured by cluster assignment", use_container_width=use_container_width)
                        
                        st.caption("""
                        **Legend**: Each colour represents a different cluster | 
                        ● Circle = Start | ■ Square = End | 
                        Click legend items to show/hide clusters | 
                        Hover over trajectories to see cluster and sequence ID
                        """)
                        
                        # ===========================
                        # ANALYSIS TOOLS
                        # ===========================
                        
                        st.markdown('---')
                        st.markdown("### Analysis Tools")
                        
                        st.info("""
                        **Advanced Analysis**: Explore cluster quality and sequence relationships
                        - **MDS Visualisation**: Project high-dimensional data to 2D/3D space
                        - **Similarity Search**: Find most similar sequences to a reference
                        - **Silhouette Analysis**: Evaluate cluster quality metrics
                        """)
                        
                        # Create tabs for different analysis tools
                        analysis_tab1, analysis_tab2, analysis_tab3 = st.tabs([
                            "MDS Visualisation", 
                            "Similarity Search", 
                            "Silhouette Analysis"
                        ])
                        
                        # ===========================
                        # TAB 1: MDS VISUALIZATION
                        # ===========================
                        with analysis_tab1:
                            st.markdown("#### Multidimensional Scaling (MDS)")
                            st.markdown("Visualise sequence clusters in 2D or 3D space based on their pairwise distances.")
                            
                            # MDS dimension selection
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                mds_dims = st.radio(
                                    "Dimensions",
                                    options=[2, 3],
                                    index=0,
                                    help="Choose 2D or 3D visualisation",
                                    key="seq_mds_dims"
                                )
                            
                            with col2:
                                if st.button("Generate MDS Plot", help="Click to compute and visualise MDS projection", key="seq_mds_button"):
                                    with st.spinner(f"Computing {mds_dims}D MDS projection..."):
                                        from sklearn.manifold import MDS
                                        
                                        # Compute MDS
                                        mds = MDS(n_components=mds_dims, dissimilarity='precomputed', random_state=42)
                                        mds_coords = mds.fit_transform(dist_matrix)
                                        
                                        # Calculate normalized stress
                                        from scipy.spatial.distance import pdist, squareform
                                        mds_distances = squareform(pdist(mds_coords))
                                        
                                        stress_normalized = np.sqrt(np.sum((dist_matrix - mds_distances) ** 2) / np.sum(dist_matrix ** 2))
                                        
                                        # Create color palette for clusters
                                        import plotly.express as px
                                        colors = px.colors.qualitative.Plotly[:n_clusters]
                                        
                                        # Create plotly figure
                                        if mds_dims == 2:
                                            fig_mds = go.Figure()
                                            
                                            for cluster_id in range(1, n_clusters + 1):
                                                mask = cluster_labels == cluster_id
                                                cluster_sequences = seq_df_clustered[mask]['ID'].values
                                                
                                                fig_mds.add_trace(go.Scatter(
                                                    x=mds_coords[mask, 0],
                                                    y=mds_coords[mask, 1],
                                                    mode='markers+text',
                                                    marker=dict(
                                                        size=12,
                                                        color=colors[cluster_id - 1],
                                                        line=dict(width=1, color='white')
                                                    ),
                                                    text=[f"S{sid}" for sid in cluster_sequences],
                                                    textposition="top center",
                                                    textfont=dict(size=9),
                                                    name=f"Cluster {cluster_id}",
                                                    hovertemplate='<b>Sequence %{text}</b><br>Cluster: ' + str(cluster_id) + '<extra></extra>'
                                                ))
                                            
                                            fig_mds.update_layout(
                                                title="2D MDS Projection of Sequence Clusters",
                                                xaxis_title="MDS Dimension 1",
                                                yaxis_title="MDS Dimension 2",
                                                height=600,
                                                hovermode='closest',
                                                showlegend=True
                                            )
                                            
                                        else:  # 3D
                                            fig_mds = go.Figure()
                                            
                                            for cluster_id in range(1, n_clusters + 1):
                                                mask = cluster_labels == cluster_id
                                                cluster_sequences = seq_df_clustered[mask]['ID'].values
                                                
                                                fig_mds.add_trace(go.Scatter3d(
                                                    x=mds_coords[mask, 0],
                                                    y=mds_coords[mask, 1],
                                                    z=mds_coords[mask, 2],
                                                    mode='markers+text',
                                                    marker=dict(
                                                        size=8,
                                                        color=colors[cluster_id - 1],
                                                        line=dict(width=1, color='white')
                                                    ),
                                                    text=[f"S{sid}" for sid in cluster_sequences],
                                                    textposition="top center",
                                                    textfont=dict(size=8),
                                                    name=f"Cluster {cluster_id}",
                                                    hovertemplate='<b>Sequence %{text}</b><br>Cluster: ' + str(cluster_id) + '<extra></extra>'
                                                ))
                                            
                                            fig_mds.update_layout(
                                                title="3D MDS Projection of Sequence Clusters",
                                                scene=dict(
                                                    xaxis_title="MDS Dimension 1",
                                                    yaxis_title="MDS Dimension 2",
                                                    zaxis_title="MDS Dimension 3"
                                                ),
                                                height=700,
                                                hovermode='closest',
                                                showlegend=True
                                            )
                                        
                                        st.plotly_chart(fig_mds, use_container_width=True)
                                        st.success(f"{mds_dims}D MDS projection computed successfully!")
                                        st.info(f"**Normalised Stress (Kruskal's Stress-1)**: {stress_normalized:.4f} ({stress_normalized*100:.2f}%) — Lower is better: <0.05 (5%) excellent, <0.10 (10%) good, <0.20 (20%) acceptable")
                        
                        # ===========================
                        # TAB 2: SIMILARITY SEARCH
                        # ===========================
                        with analysis_tab2:
                            st.markdown("#### Top-K Similar Sequences")
                            st.markdown("Find sequences most similar to a selected reference sequence.")
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Select reference sequence
                                reference_idx = st.selectbox(
                                    "Select reference sequence",
                                    options=range(len(seq_df)),
                                    format_func=lambda i: f"Sequence {seq_df.iloc[i]['ID']} (Cluster {cluster_labels[i]})",
                                    help="Choose a sequence to find similar ones",
                                    key="seq_ref_select"
                                )
                            
                            with col2:
                                # Select number of similar sequences to show
                                k_similar = st.slider(
                                    "Number of similar sequences (K)",
                                    min_value=1,
                                    max_value=min(20, len(seq_df) - 1),
                                    value=5,
                                    help="How many similar sequences to display",
                                    key="seq_k_similar"
                                )
                            
                            if st.button("Find Similar Sequences", key="seq_find_similar"):
                                with st.spinner("Searching for similar sequences..."):
                                    # Get distances from reference sequence to all others
                                    distances = dist_matrix[reference_idx].copy()
                                    
                                    # Set distance to self as infinity to exclude it
                                    distances[reference_idx] = np.inf
                                    
                                    # Find K most similar (smallest distances)
                                    similar_indices = np.argsort(distances)[:k_similar]
                                    
                                    # Create results dataframe
                                    results_df = pd.DataFrame({
                                        'Rank': range(1, k_similar + 1),
                                        'Sequence ID': [seq_df.iloc[i]['ID'] for i in similar_indices],
                                        'Cluster': [cluster_labels[i] for i in similar_indices],
                                        'Length': [seq_df.iloc[i]['Length'] for i in similar_indices],
                                        'Distance': distances[similar_indices],
                                        'Similarity Score': 1 / (1 + distances[similar_indices])
                                    })
                                    
                                    # Display reference info
                                    ref_sid = seq_df.iloc[reference_idx]['ID']
                                    ref_cluster = cluster_labels[reference_idx]
                                    ref_length = seq_df.iloc[reference_idx]['Length']
                                    
                                    st.markdown(f"**Reference Sequence**: S{ref_sid} (Cluster {ref_cluster}, Length {ref_length})")
                                    st.markdown(f"**Top {k_similar} Most Similar Sequences:**")
                                    
                                    # Format and display results
                                    st.dataframe(
                                        results_df.style.format({
                                            'Distance': '{:.4f}',
                                            'Similarity Score': '{:.4f}'
                                        }).background_gradient(subset=['Similarity Score'], cmap='Greens'),
                                        use_container_width=True,
                                        height=min(400, len(results_df) * 35 + 38)
                                    )
                                    
                                    # Cluster distribution analysis
                                    same_cluster = sum(results_df['Cluster'] == ref_cluster)
                                    st.markdown(f"**Cluster Analysis**: {same_cluster}/{k_similar} similar sequences are in the same cluster as the reference")
                                    
                                    if same_cluster == k_similar:
                                        st.success("All similar sequences are in the same cluster - excellent clustering!")
                                    elif same_cluster >= k_similar * 0.7:
                                        st.info("Most similar sequences are in the same cluster - good clustering quality")
                                    else:
                                        st.warning("Many similar sequences are in different clusters - consider adjusting cluster count")
                        
                        # ===========================
                        # TAB 3: SILHOUETTE ANALYSIS
                        # ===========================
                        with analysis_tab3:
                            st.markdown("#### Silhouette Analysis")
                            st.markdown("Evaluate cluster quality using silhouette coefficients. Values range from -1 to 1:")
                            st.markdown("- **Close to 1**: Well-clustered, far from neighboring clusters")
                            st.markdown("- **Close to 0**: Near the decision boundary between clusters")
                            st.markdown("- **Negative**: Possibly assigned to wrong cluster")
                            
                            if st.button("Calculate Silhouette Scores", key="seq_silhouette"):
                                with st.spinner("Computing silhouette analysis..."):
                                    from sklearn.metrics import silhouette_score, silhouette_samples
                                    
                                    # Compute silhouette scores
                                    overall_score = silhouette_score(dist_matrix, cluster_labels, metric='precomputed')
                                    sample_scores = silhouette_samples(dist_matrix, cluster_labels, metric='precomputed')
                                    
                                    # Display overall score
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        st.metric("Overall Silhouette Score", format_number(overall_score, 4))
                                    with col2:
                                        st.metric("Number of Clusters", n_clusters)
                                    with col3:
                                        avg_cluster_size = len(cluster_labels) / n_clusters
                                        st.metric("Avg Cluster Size", format_number(avg_cluster_size, 1))
                                    
                                    # Quality interpretation
                                    if overall_score > 0.7:
                                        st.success("**Excellent** clustering structure!")
                                    elif overall_score > 0.5:
                                        st.success("**Good** clustering quality")
                                    elif overall_score > 0.3:
                                        st.info("**Moderate** clustering quality")
                                    else:
                                        st.warning("**Poor** clustering - consider different parameters")
                                    
                                    st.markdown("---")
                                    st.markdown("**Per-Cluster Silhouette Scores:**")
                                    
                                    # Create per-cluster analysis
                                    cluster_stats_sil = []
                                    for cluster_id in range(1, n_clusters + 1):
                                        mask = cluster_labels == cluster_id
                                        cluster_scores = sample_scores[mask]
                                        
                                        cluster_stats_sil.append({
                                            'Cluster': cluster_id,
                                            'Size': mask.sum(),
                                            'Mean Score': cluster_scores.mean(),
                                            'Min Score': cluster_scores.min(),
                                            'Max Score': cluster_scores.max(),
                                            'Std Dev': cluster_scores.std()
                                        })
                                    
                                    cluster_stats_sil_df = pd.DataFrame(cluster_stats_sil)
                                    
                                    # Display cluster statistics
                                    st.dataframe(
                                        cluster_stats_sil_df.style.format({
                                            'Mean Score': '{:.4f}',
                                            'Min Score': '{:.4f}',
                                            'Max Score': '{:.4f}',
                                            'Std Dev': '{:.4f}'
                                        }).background_gradient(subset=['Mean Score'], cmap='RdYlGn'),
                                        use_container_width=True
                                    )
                                    
                                    # Create silhouette plot
                                    import plotly.express as px
                                    colors = px.colors.qualitative.Plotly[:n_clusters]
                                    
                                    fig_silhouette = go.Figure()
                                    
                                    y_lower = 10
                                    for cluster_id in range(1, n_clusters + 1):
                                        mask = cluster_labels == cluster_id
                                        cluster_scores = sample_scores[mask]
                                        cluster_scores.sort()
                                        
                                        y_upper = y_lower + len(cluster_scores)
                                        
                                        color = colors[cluster_id - 1]
                                        fig_silhouette.add_trace(go.Bar(
                                            x=cluster_scores,
                                            y=list(range(y_lower, y_upper)),
                                            orientation='h',
                                            marker=dict(color=color),
                                            name=f"Cluster {cluster_id}",
                                            hovertemplate='Silhouette: %{x:.3f}<extra></extra>'
                                        ))
                                        
                                        y_lower = y_upper + 10
                                    
                                    # Add average score line
                                    fig_silhouette.add_vline(
                                        x=overall_score,
                                        line=dict(color="red", width=2, dash="dash"),
                                        annotation_text=f"Average: {overall_score:.3f}",
                                        annotation_position="top"
                                    )
                                    
                                    fig_silhouette.update_layout(
                                        title="Silhouette Plot for Each Cluster",
                                        xaxis_title="Silhouette Coefficient",
                                        yaxis_title="Cluster",
                                        height=max(400, n_clusters * 100),
                                        showlegend=True,
                                        barmode='overlay'
                                    )
                                    
                                    st.plotly_chart(fig_silhouette, use_container_width=True)
                                    st.success("Silhouette analysis complete!")
                
                with seq_tab2:
                    st.subheader("Pairwise Sequence Alignment")
                    
                    if len(sequences_data) < 2:
                        st.info("Need at least 2 sequences for pairwise alignment.")
                    else:
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            seq1_idx = st.selectbox(
                                "Sequence 1",
                                range(len(sequences_data)),
                                format_func=lambda i: sequences_data[i]['ID'],
                                key="seq1_select"
                            )
                        
                        with col2:
                            seq2_idx = st.selectbox(
                                "Sequence 2",
                                range(len(sequences_data)),
                                format_func=lambda i: sequences_data[i]['ID'],
                                index=min(1, len(sequences_data) - 1),
                                key="seq2_select"
                            )
                        
                        seq1 = raw_sequences[seq1_idx]  # Use raw list form
                        seq2 = raw_sequences[seq2_idx]  # Use raw list form
                        
                        # Alignment type
                        align_type = st.radio(
                            "Alignment type",
                            ["Global (Needleman-Wunsch)", "Local (Longest Common Substring)"],
                            help="""
                            **Global (Needleman-Wunsch)**: Aligns entire sequences from start to end, allowing matches, mismatches, and gaps. Best for similar-length sequences.
                            
                            **Local (Longest Common Substring)**: Finds the longest CONTINUOUS sequence that appears in both trajectories without interruptions. Must be 100% exact matches with no gaps within the match.
                            
                            Example for Local:
                            • Seq1: A-B-A-C-B-T-E
                            • Seq2: D-B-A-C-T-E
                            • Result: B-A-C (continuous in both, length=3)
                            • NOT B-A-C-T-E (would skip the B in middle of Seq1)
                            """,
                            key="seq_align_type"
                        )
                        
                        # Alignment parameters
                        st.write("**Alignment Parameters**")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            match_score = st.number_input("Match score", -5, 10, 2, key="align_match")
                        with col2:
                            mismatch_penalty = st.number_input("Mismatch penalty", -10, 5, -1, key="align_mismatch")
                        with col3:
                            gap_penalty = st.number_input("Gap penalty", -10, 5, -1, key="align_gap")
                        
                        # Perform alignment
                        if align_type.startswith("Global"):
                            result = sequence_analysis.needleman_wunsch(seq1, seq2, match_score, mismatch_penalty, gap_penalty)
                            align_method = "Global"
                        else:
                            result = sequence_analysis.smith_waterman(seq1, seq2, match_score, mismatch_penalty, gap_penalty)
                            align_method = "Local"
                        
                        # Display results
                        st.markdown("---")
                        st.write(f"**{align_method} Alignment Results**")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            if align_method == "Local":
                                st.metric("Substring Length", f"{int(result['score'])} symbols")
                            else:
                                st.metric("Alignment Score", format_number(result['score'], 1))
                        with col2:
                            if 'start1' in result:
                                st.metric("Start positions", f"Seq1:{result['start1']}, Seq2:{result['start2']}")
                            else:
                                matches = sum(1 for a, b in zip(result['aligned_seq1'], result['aligned_seq2']) if a == b and a != '-')
                                st.metric("Matches", matches)
                        
                        # Show the actual LCS for Local alignment
                        if align_method == "Local" and 'lcs' in result and result['lcs']:
                            st.success(f"**Longest Common Substring found:** `{'  →  '.join(result['lcs'])}`")
                        
                        # Display alignment
                        st.write("**Aligned Sequences:**")
                        
                        aligned1 = result['aligned_seq1']  # Now a list
                        aligned2 = result['aligned_seq2']  # Now a list
                        
                        # Format alignment with colors and delimiters
                        alignment_html = "<div style='font-family: monospace; font-size: 14px;'>"
                        alignment_html += f"<div><b>{sequences_data[seq1_idx]['ID']}:</b> "
                        
                        for c1, c2 in zip(aligned1, aligned2):
                            if c1 == c2 and c1 != '-':
                                colour = 'green'
                            elif c1 == '-' or c2 == '-':
                                colour = 'red'
                            else:
                                colour = 'orange'
                            # Add delimiter after each token
                            alignment_html += f"<span style='color: {colour};'>{c1}</span>-"
                        
                        # Remove trailing delimiter
                        alignment_html = alignment_html.rstrip('-')
                        alignment_html += "</div><div><b>" + f"{sequences_data[seq2_idx]['ID']}:</b> "
                        
                        for c1, c2 in zip(aligned1, aligned2):
                            if c1 == c2 and c1 != '-':
                                colour = 'green'
                            elif c1 == '-' or c2 == '-':
                                colour = 'red'
                            else:
                                colour = 'orange'
                            # Add delimiter after each token
                            alignment_html += f"<span style='color: {colour};'>{c2}</span>-"
                        
                        # Remove trailing delimiter
                        alignment_html = alignment_html.rstrip('-')
                        alignment_html += "</div></div>"
                        
                        st.markdown(alignment_html, unsafe_allow_html=True)
                        st.caption("Match | Mismatch | Gap")
                        
                        # Compute statistics
                        total_len = len(aligned1)
                        matches = sum(1 for a, b in zip(aligned1, aligned2) if a == b and a != '-')
                        mismatches = sum(1 for a, b in zip(aligned1, aligned2) if a != b and a != '-' and b != '-')
                        gaps = sum(1 for a, b in zip(aligned1, aligned2) if a == '-' or b == '-')
                        
                        st.write("**Alignment Statistics:**")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total length", total_len)
                        with col2:
                            st.metric("Matches", f"{matches} ({format_number(100*matches/total_len, 1)}%)")
                        with col3:
                            st.metric("Mismatches", f"{mismatches} ({format_number(100*mismatches/total_len, 1)}%)")
                        with col4:
                            st.metric("Gaps", f"{gaps} ({format_number(100*gaps/total_len, 1)}%)")
                
                with seq_tab3:
                    st.subheader("N-gram Pattern Analysis")
                    
                    n_gram_size = st.slider("N-gram size", 2, 5, 2, key="seq_ngram_size")
                    
                    # Extract n-grams from all sequences using raw form
                    all_ngrams = Counter()
                    for seq in raw_sequences:
                        if sequence_type == "Per-entity":  # Only for simple sequences
                            ngrams = sequence_analysis.extract_ngrams(seq, n_gram_size)
                            all_ngrams.update(ngrams)
                    
                    if sequence_type == "Multi-entity":
                        st.info("N-gram analysis works best with per-entity sequences. Switch to 'Per-entity' mode for detailed pattern analysis.")
                    elif not all_ngrams:
                        st.warning("No n-grams found. Sequences may be too short.")
                    else:
                        # Display top patterns
                        top_n = st.slider("Show top N patterns", 5, 50, 20, key="seq_top_ngrams")
                        
                        most_common = all_ngrams.most_common(top_n)
                        
                        # Convert tuples to delimited strings for display
                        ngram_df = pd.DataFrame(most_common, columns=['Pattern', 'Frequency'])
                        ngram_df['Pattern'] = ngram_df['Pattern'].apply(lambda x: '-'.join(x))
                        ngram_df['Percentage'] = (100 * ngram_df['Frequency'] / ngram_df['Frequency'].sum()).round(2)
                        
                        st.write(f"**Top {top_n} {n_gram_size}-grams:**")
                        st.dataframe(ngram_df, use_container_width=True, height=400)
                        
                        # Visualize frequency
                        fig_ngram = go.Figure(data=[
                            go.Bar(
                                x=ngram_df['Pattern'],
                                y=ngram_df['Frequency'],
                                text=ngram_df['Frequency'],
                                textposition='auto',
                                marker=dict(color='steelblue')
                            )
                        ])
                        
                        fig_ngram.update_layout(
                            title=f"Most Common {n_gram_size}-grams",
                            xaxis_title="Pattern",
                            yaxis_title="Frequency",
                            height=400
                        )
                        
                        render_interactive_chart(fig_ngram)
                        
                        # Per-sequence n-gram analysis
                        st.write("**Per-Sequence N-gram Breakdown:**")
                        
                        for idx, seq_data in enumerate(sequences_data):
                            seq = raw_sequences[idx]  # Use raw list form
                            # Show preview with delimiter
                            preview = '-'.join(seq[:20]) + ('...' if len(seq) > 20 else '')
                            with st.expander(f"{seq_data['ID']} - {preview}"):
                                seq_ngrams = sequence_analysis.extract_ngrams(seq, n_gram_size)
                                if seq_ngrams:
                                    seq_ngram_df = pd.DataFrame(
                                        seq_ngrams.most_common(10),
                                        columns=['Pattern', 'Count']
                                    )
                                    # Convert tuples to delimited strings for display
                                    seq_ngram_df['Pattern'] = seq_ngram_df['Pattern'].apply(lambda x: '-'.join(x))
                                    st.dataframe(seq_ngram_df, use_container_width=True)
                                else:
                                    st.info("No n-grams in this sequence.")
    
    elif analysis_method == "PDP Analysis":
        st.header("PDP (Point Descriptor Precedence)", help="""
**PDP compares trajectories using relative position relationships (qualitative calculus).**

Instead of comparing exact coordinates, PDP compares whether objects are relatively positioned to the left/right/same in x and above/below/same in y.

**Four PDP Variants:**

- **Fundamental**: Basic qualitative comparison
- **Buffer**: Add virtual points around each position (left/right for Buffer X, below/above for Buffer Y)
- **Rough**: Treat positions within a tolerance as equal in comparisons
- **Buffer + Rough**: Combined approach (most flexible)

**Use Cases:**

- Compare tactical patterns independent of exact positions
- Find similar movement strategies across different areas
- Robust to small measurement noise
""")
        
        # Initialize PDP session state
        pdp_analysis.initialize_pdp_session_state()
        
        # Use selections from sidebar (or the configurations handed over by Sequence Analysis)
        selected_configs = st.session_state.shared_selected_configs
        selected_objects = st.session_state.shared_selected_objects
        selected_configs = pdp_handoff_configs(selected_configs, selected_objects)

        # Time range
        min_time = float(df['tst'].min())
        max_time = float(df['tst'].max())

        st.markdown("---")
        st.subheader("PDP Configuration")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**Time Range**")
            # Both inputs use the data's fixed bounds, so changing one never resets the other
            init_time_range("pdp_start", "pdp_end", min_time, max_time)
            start_time = st.number_input(
                "Start time",
                min_value=min_time,
                max_value=max_time,
                step=0.01,
                format="%.2f",
                key="pdp_start"
            )
            end_time = st.number_input(
                "End time",
                min_value=min_time,
                max_value=max_time,
                step=0.01,
                format="%.2f",
                key="pdp_end"
            )
            pdp_range_valid = time_range_valid(start_time, end_time)
        
        with col2:
            st.write("**Window Settings**")
            
            # Calculate maximum window length based on actual data
            # Filter data to get unique timestamps in the selected time range and configs
            filtered_df = df[
                (df['tst'] >= start_time) & 
                (df['tst'] <= end_time) & 
                (df['config_source'].isin(selected_configs)) &
                (df['obj'].isin(selected_objects))
            ]
            max_window_length = len(filtered_df['tst'].unique()) if len(filtered_df) > 0 else 1
            max_window_length = max(1, max_window_length)  # Ensure at least 1

            # Keep the chosen window while it fits; otherwise adjust it visibly
            # (assigned again before the slider: a slider whose range changes is a new widget for Streamlit)
            chosen_window = st.session_state.get('pdp_window')
            if chosen_window is not None and chosen_window > max_window_length:
                st.session_state.pdp_window = max_window_length
                st.info(f"Window length adjusted from {chosen_window} to {max_window_length}: only "
                        f"{max_window_length} time step(s) are available in the selected range and data.")
            elif chosen_window is not None:
                st.session_state.pdp_window = chosen_window

            # Handle edge case where max_window_length <= 1 (slider needs min < max)
            if max_window_length <= 1:
                window_length = 1
                st.info(f"Window length fixed at 1 (only {max_window_length} timestamp(s) available in selected range)")
            else:
                window_length = st.slider(
                    "Window length (timestamps)",
                    min_value=1,
                    max_value=max_window_length,
                    **widget_default("pdp_window", min(3, max_window_length)),
                    help=f"Number of consecutive time steps to analyse together (max: {max_window_length} timestamps available)",
                    key="pdp_window"
                )
        
        with col3:
            st.write("**Buffer and Rough Parameters**")
            # The variant selector comes later on the page; its current value is already in session state
            chosen_variants = st.session_state.get('pdp_variants', ["Fundamental"])
            buffer_users = [v for v in chosen_variants if v in ("Buffer", "Buffer + Rough")]
            rough_users = [v for v in chosen_variants if v in ("Rough", "Buffer + Rough")]
            st.caption("Values are used only by the matching variants chosen in "
                       "**Select PDP Variants to Compute** below.  \n"
                       + (f"Buffer: used by {', '.join(buffer_users)}." if buffer_users
                          else "Buffer: not used (Buffer variants not selected).")
                       + "  \n"
                       + (f"Rough: used by {', '.join(rough_users)}." if rough_users
                          else "Rough: not used (Rough variants not selected)."))

            buffer_x = st.number_input(
                "Buffer X (m)",
                min_value=0.0,
                max_value=5.0,
                value=1.0,
                step=0.1,
                format="%.2f",
                help="Buffer zone size in x direction",
                key="pdp_buffer_x"
            )
            buffer_y = st.number_input(
                "Buffer Y (m)",
                min_value=0.0,
                max_value=5.0,
                value=1.0,
                step=0.1,
                format="%.2f",
                help="Buffer zone size in y direction",
                key="pdp_buffer_y"
            )
            
            rough_x = st.number_input(
                "Rough X (m)",
                min_value=0.0,
                max_value=5.0,
                value=0.5,
                step=0.1,
                format="%.2f",
                help="Tolerance for 'equal' in x direction",
                key="pdp_rough_x"
            )
            rough_y = st.number_input(
                "Rough Y (m)",
                min_value=0.0,
                max_value=5.0,
                value=0.5,
                step=0.1,
                format="%.2f",
                help="Tolerance for 'equal' in y direction",
                key="pdp_rough_y"
            )
        
        # Reference system (G2/R2/R4/C4): separate from the Buffer/Rough variants and from external points
        st.markdown("---")
        pdp_reference = pdp_reference_ui.reference_controls(df)

        # External Points Section
        st.markdown("---")
        st.subheader("External Reference Points")
        st.caption("Add static reference points to differentiate absolute positions")
        
        # Initialize session state for external points
        if 'pdp_external_points' not in st.session_state:
            st.session_state.pdp_external_points = []
        if 'pdp_manual_points' not in st.session_state:
            st.session_state.pdp_manual_points = []
        
        use_external_points = st.checkbox(
            "Enable External Reference Points",
            **widget_default("pdp_use_external", False),
            help="Add static reference points (e.g., fixed landmarks) that stay fixed during analysis. "
                 "This helps differentiate configurations with similar relative movements but different absolute positions. "
                 "In the Buffer variants, external points get buffer points as well, like the moving objects.",
            key="pdp_use_external"
        )
        
        if use_external_points:
            # Predefined points are tennis court landmarks, so only offer them for the Tennis court type
            is_tennis = st.session_state.court_type == 'Tennis'
            col_preset, col_manual = st.columns(2)

            with col_preset:
                if is_tennis:
                    st.write("**Predefined Tennis Court Points**")

                    # Get available reference points from pdp_analysis module
                    ref_points_dict = pdp_analysis.get_reference_points_dict()
                    ref_point_names = list(ref_points_dict.keys())

                    selected_preset_points = st.multiselect(
                        "Select predefined points",
                        options=ref_point_names,
                        default=[],
                        help="Choose from predefined tennis court reference points",
                        key="pdp_preset_points"
                    )

                    # Show selected points info
                    if selected_preset_points:
                        st.write("**Selected points:**")
                        for point_name in selected_preset_points:
                            x, y, desc = ref_points_dict[point_name]
                            st.caption(f"• {point_name}: ({x:.2f}, {y:.2f})")
                else:
                    st.write("**Predefined Points**")
                    st.caption("Predefined reference points are only available for the Tennis court type. "
                               "Use manual point input instead.")
                    selected_preset_points = []

            with col_manual:
                st.write("**Manual Point Input**")
                
                with st.expander("Find coordinates from a measured observation"):
                    show_observation_lookup(df)

                # Input for adding a custom point
                custom_name = st.text_input(
                    "Point name",
                    value="",
                    placeholder="e.g., My Reference Point",
                    key="pdp_custom_name"
                )

                # No coordinate limits; 8 decimals keep the precision of copied observations
                col_x, col_y = st.columns(2)
                with col_x:
                    custom_x = st.number_input(
                        "X coordinate (m)",
                        **widget_default("pdp_custom_x", 0.0),
                        step=0.1,
                        format="%.8f",
                        key="pdp_custom_x"
                    )
                with col_y:
                    custom_y = st.number_input(
                        "Y coordinate (m)",
                        **widget_default("pdp_custom_y", 0.0),
                        step=0.1,
                        format="%.8f",
                        key="pdp_custom_y"
                    )
                st.caption("The candidate is shown as an open diamond in the preview below. It is not used "
                           "until you click **Add Custom Point**.")

                if st.button("Add Custom Point", key="pdp_add_custom"):
                    if custom_name:
                        new_point = (custom_name, custom_x, custom_y)
                        if new_point in st.session_state.pdp_manual_points:
                            st.info("This point (same name and coordinates) is already in the list.")
                        else:
                            st.session_state.pdp_manual_points.append(new_point)
                            st.success(f"Added: {custom_name} ({custom_x:.10g}, {custom_y:.10g})")
                            st.rerun()
                    else:
                        st.warning("Please enter a point name")

                # Show and manage manual points
                if st.session_state.pdp_manual_points:
                    st.write("**Custom points added:**")
                    manual_names = [p[0] for p in st.session_state.pdp_manual_points]
                    for i, (name, x, y) in enumerate(st.session_state.pdp_manual_points):
                        col_info, col_del = st.columns([3, 1])
                        with col_info:
                            # Points sharing a name stay separate points; the number tells them apart
                            st.caption(f"• #{i + 1} {name}: ({x:.10g}, {y:.10g})"
                                       + (" (name shared with another point)" if manual_names.count(name) > 1 else ""))
                        with col_del:
                            if st.button("", key=f"pdp_del_manual_{i}"):
                                st.session_state.pdp_manual_points.pop(i)
                                st.rerun()
                    
                    if st.button("Clear All Custom Points", key="pdp_clear_manual"):
                        st.session_state.pdp_manual_points = []
                        st.rerun()
            
            # Combine all external points
            all_external_points = []
            
            # Add preset points
            for point_name in selected_preset_points:
                x, y, _ = ref_points_dict[point_name]
                all_external_points.append((point_name, x, y))
            
            # Add manual points
            all_external_points.extend(st.session_state.pdp_manual_points)
            
            # Store combined external points in session state
            st.session_state.pdp_external_points = all_external_points
            
            # Show summary and visualization
            if not all_external_points:
                st.warning("**External points: ON, but no points chosen yet.** Nothing is added until you "
                           "select or add a point.")
            if all_external_points:
                st.info(f"**External points: ON.** {len(all_external_points)} point(s) included in the next "
                        "computation: " + "; ".join(f"{n} ({x:.10g}, {y:.10g})" for n, x, y in all_external_points))

            # Preview: selected trajectories, points in the list and the candidate from the fields
            # (on the tennis court only when Tennis is selected)
            with st.expander("Preview External Points", expanded=True):
                fig_ext = create_tennis_court() if is_tennis else create_pitch_figure('No selection')
                label_color = 'white' if is_tennis else 'black'
                preview_xs, preview_ys = [], []

                # Selected configurations and objects in the PDP time range (thin lines, for orientation)
                traj = df[df['config_source'].isin(selected_configs) & df['obj'].isin(selected_objects) &
                          (df['tst'] >= start_time) & (df['tst'] <= end_time)]
                for config in sorted(traj['config_source'].unique(), key=config_sort_key):
                    xs, ys, hover = [], [], []
                    for obj, part in traj[traj['config_source'] == config].sort_values('tst').groupby('obj'):
                        xs += list(part['x']) + [None]
                        ys += list(part['y']) + [None]
                        hover += [f"{config}, object {obj}, tst {t:g}" for t in part['tst']] + [None]
                    preview_xs += xs
                    preview_ys += ys
                    fig_ext.add_trace(go.Scatter(
                        x=xs, y=ys, mode='lines+markers', name=str(config),
                        line=dict(width=1.5), marker=dict(size=4), opacity=0.7, text=hover,
                        hovertemplate='%{text}<br>X: %{x:.4f} m<br>Y: %{y:.4f} m<extra></extra>'))

                # Points in the list (used in the next computation)
                if all_external_points:
                    fig_ext.add_trace(go.Scatter(
                        x=[p[1] for p in all_external_points],
                        y=[p[2] for p in all_external_points],
                        mode='markers+text',
                        marker=dict(size=14, color='red', symbol='star', line=dict(width=2, color='white')),
                        text=[f"#{i + 1} {p[0]}" for i, p in enumerate(all_external_points)],
                        textposition='top center',
                        textfont=dict(size=10, color=label_color),
                        name='External points (in the list)',
                        hovertemplate='<b>%{text}</b> (in the list)<br>X: %{x:.4f} m<br>Y: %{y:.4f} m<extra></extra>'
                    ))
                    preview_xs += [p[1] for p in all_external_points]
                    preview_ys += [p[2] for p in all_external_points]

                # Candidate from the X/Y fields (not used until added)
                fig_ext.add_trace(go.Scatter(
                    x=[custom_x], y=[custom_y], mode='markers',
                    marker=dict(size=13, color='rgba(0,0,0,0)', symbol='diamond-open',
                                line=dict(width=2.5, color='darkorange')),
                    name='Candidate (not added)',
                    hovertemplate='Candidate (not added)<br>X: %{x:.4f} m<br>Y: %{y:.4f} m<extra></extra>'
                ))
                preview_xs.append(custom_x)
                preview_ys.append(custom_y)

                # Initial view and "Reset axes" cover all of the above; zooming is kept across reruns
                fit_axes_to_data(fig_ext, preview_xs, preview_ys)
                fig_ext.update_layout(
                    title=dict(text="External Reference Points: preview", font=dict(size=14, color=label_color)),
                    height=500,
                    showlegend=True,
                    uirevision='pdp-external-preview',
                    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01,
                                bgcolor='rgba(255,255,255,0.8)', font=dict(color='black'))
                )

                st.plotly_chart(fig_ext, use_container_width=True, key="pdp_external_points_preview")
                st.caption("Lines: selected configurations and objects in the PDP time range (ground-plane "
                           "coordinates as in the file). Stars: points in the list. Open diamond: the candidate "
                           "from the X/Y fields. Use **Reset axes** in the chart toolbar to fit everything.")
        else:
            st.session_state.pdp_external_points = []
            st.caption("**External points: OFF.** Not included in the next computation.")

        if not selected_configs or not selected_objects:
            st.warning("Please select at least one configuration and one object from the sidebar.")
        elif len(selected_configs) < 2:
            st.warning("Please select at least 2 configurations to compute distances.")
        else:
            # Check if we need to recompute
            if 'pdp_results_all' not in st.session_state:
                st.info("Select variants and click Compute to start analysis.")
            
            st.markdown("---")
            
            # Variant Selection
            st.subheader("Analysis Options")
            variants_to_compute = st.multiselect(
                "Select PDP Variants to Compute",
                options=["Fundamental", "Buffer", "Rough", "Buffer + Rough"],
                default=None if "pdp_variants" in st.session_state else ["Fundamental"],
                key="pdp_variants",
                help="Choose which variants to calculate. Fundamental is the baseline and ignores the Buffer and "
                     "Rough fields. Buffer, Rough and Buffer + Rough use the Buffer and Rough Parameters above."
            )
            
            # Map display names to internal keys
            variant_map_reverse = {
                "Fundamental": "fundamental",
                "Buffer": "buffer",
                "Rough": "rough",
                "Buffer + Rough": "buffer_rough"
            }
            
            selected_variant_keys = [variant_map_reverse[v] for v in variants_to_compute]
            
            external_for_run = (st.session_state.get('pdp_external_points', [])
                                if st.session_state.get('pdp_use_external', False) else [])
            current_run_signature = pdp_analysis.pdp_run_signature(
                df, selected_configs, selected_objects, start_time, end_time, window_length,
                buffer_x, buffer_y, rough_x, rough_y, selected_variant_keys, external_for_run,
                reference_key=pdp_reference.run_key(selected_variant_keys))
            reference_blockers = pdp_reference.blockers(selected_variant_keys, external_for_run)
            for blocker in reference_blockers:
                st.error(blocker)
            pdp_can_compute = pdp_range_valid and not reference_blockers
            pending_settings = pdp_settings_record(
                df, selected_configs, selected_objects, start_time, end_time, window_length,
                selected_variant_keys, (buffer_x, buffer_y), (rough_x, rough_y), external_for_run)
            with st.container(border=True):
                st.markdown("**Next computation** (settings as entered now)")
                show_pdp_settings(pending_settings, *(((buffer_x, buffer_y), (rough_x, rough_y)) if pdp_reference.is_g2
                                                      else (None, None)))
            st.caption("PDP Analysis compares whole configurations, including all selected objects: its clustering, "
                       "MDS and rankings group configurations. To group individual object trajectories, use the "
                       "separate **Clustering** method in the sidebar. After changing inputs, compute again "
                       "before interpreting results.")

            # Compute button
            if st.button("Compute PDP Analysis", type="primary", key="compute_pdp", disabled=not pdp_can_compute,
                         help=None if pdp_can_compute else
                         ("Start time is after End time: correct the time range first." if not pdp_range_valid
                          else "This reference system cannot be computed now: see the message above.")):
                if not selected_variant_keys:
                    st.error("Please select at least one variant to compute.")
                else:
                    # Get external points from session state and convert to tuple for caching
                    external_points_list = st.session_state.get('pdp_external_points', []) if st.session_state.get('pdp_use_external', False) else []
                    external_points = tuple(external_points_list) if external_points_list else None
                    
                    # Parameters per variant (Fundamental uses none)
                    if pdp_reference.is_g2:
                        variant_params = {k: pdp_analysis.pdp_variant_parameters(k, buffer_x, buffer_y, rough_x, rough_y)
                                          for k in PDP_VARIANT_NAMES}
                    else:   # Buffer/Rough per descriptor; external points projected like the trajectories
                        variant_params = {k: dict(pdp_reference.variant_parameters(k),
                                                  external_descriptors=pdp_reference.external_values(external_points))
                                          for k in PDP_VARIANT_NAMES}
                    n_pairs = len(selected_configs) * (len(selected_configs) - 1) // 2
                    run_settings = pdp_settings_text(
                        len(selected_configs), selected_objects, start_time, end_time, window_length,
                        selected_variant_keys, (buffer_x, buffer_y), (rough_x, rough_y), len(external_points or ()))
                    st.session_state.pop('pdp_failure', None)
                    results_all = {}
                    config_ids = None
                    stage = "preparing the calculation"

                    with st.status(f"Computing PDP analysis: {len(selected_variant_keys)} variant(s), "
                                   f"{n_pairs:,} configuration pairs per variant", expanded=True) as status:
                        progress = PdpProgress(selected_variant_keys)
                        try:
                            # Descriptor channels: each point transformed once per reference definition
                            # (G2 uses x/y unchanged)
                            stage = "reference-system descriptors"
                            run_df = pdp_reference.channels(df)
                            for variant_key in [k for k in variant_params if k in selected_variant_keys]:
                                stage = f"distance calculation ({PDP_VARIANT_NAMES[variant_key]} variant)"
                                progress.start(variant_key)
                                results_all[variant_key], c_ids = pdp_analysis.compute_pdp_distance_matrix(
                                    run_df, tuple(selected_configs), tuple(selected_objects),
                                    start_time, end_time,
                                    window_length=window_length,
                                    pdp_variant=variant_key,
                                    external_points=external_points,
                                    progress=progress,
                                    descriptors=pdp_reference.descriptors,
                                    reference_key=pdp_reference.key,
                                    **variant_params[variant_key]
                                )
                                if config_ids is None: config_ids = c_ids
                            run_lines = progress.finish()

                            # Initial clustering (no measurable fraction: the status spinner shows it is running)
                            stage = "clustering"
                            st.write("Clustering: choosing the recommended number of clusters and building the hierarchy")
                            first_key = selected_variant_keys[0]
                            optimal_n = pdp_analysis.detect_optimal_clusters(results_all[first_key])
                            cluster_labels, linkage_matrix = pdp_analysis.perform_hierarchical_clustering(
                                results_all[first_key], optimal_n
                            )
                        except Exception as exc:
                            status.update(label=f"PDP calculation failed during: {stage}", state="error")
                            st.session_state.pdp_failure = {
                                'stage': stage, 'signature': current_run_signature, 'settings': run_settings,
                                'completed': [PDP_VARIANT_NAMES[k] for k in results_all],
                                'error_type': type(exc).__name__, 'details': traceback.format_exc()}
                        else:
                            status.update(label=f"PDP analysis ready ({time.perf_counter() - progress.started:.1f} s)",
                                          state="complete", expanded=False)

                    if 'pdp_failure' not in st.session_state:
                        st.session_state.pdp_last_run_report = {'signature': current_run_signature,
                                                                'lines': run_lines}
                        # Store results
                        st.session_state.pdp_results_all = results_all
                        st.session_state.pdp_run_signature = current_run_signature
                        st.session_state.pdp_run_settings = pending_settings
                        st.session_state.pdp_config_ids = config_ids
                        
                        # Store parameters for normalized distance calculation (use different keys to avoid widget conflicts)
                        st.session_state.pdp_norm_n_objects = len(selected_objects)
                        st.session_state.pdp_norm_window_length = window_length
                        st.session_state.pdp_norm_n_external_points = len(external_points) if external_points else 0
                        st.session_state.pdp_norm_n_descriptors = len(pdp_reference.descriptor_ids)
                        st.session_state.pdp_norm_buffer_x = buffer_x
                        st.session_state.pdp_norm_buffer_y = buffer_y
                        # Buffered axes (G2) or descriptors (R/C): sets the points per original point
                        st.session_state.pdp_norm_buffers = ((buffer_x, buffer_y) if pdp_reference.is_g2
                                                             else pdp_reference.buffers())
                        st.session_state.pdp_norm_n_windows = pdp_analysis.pdp_count_windows(
                            df, selected_configs, selected_objects, start_time, end_time, window_length)
                        
                        # Set default active variant (first available)
                        st.session_state.pdp_active_variant = first_key
                        st.session_state.pdp_distance_matrix = results_all[first_key]

                        # Initial clustering (computed above)
                        st.session_state.pdp_optimal_n = optimal_n
                        st.session_state.pdp_current_n = optimal_n
                        st.session_state.pdp_cluster_labels = cluster_labels
                        st.session_state.pdp_linkage_matrix = linkage_matrix
                        st.rerun()

            # Outcome of the last Compute for these settings (shown once after a success, kept after a failure)
            failure = st.session_state.get('pdp_failure')
            if failure and failure['signature'] == current_run_signature:
                show_pdp_failure(failure)
            report = st.session_state.pop('pdp_last_run_report', None)
            if report and report['signature'] == current_run_signature:
                st.success("**PDP analysis ready.**  \n" + "  \n".join(report['lines']))

            # SELECTION LOGIC
            if (st.session_state.get('pdp_results_all') and
                    st.session_state.get('pdp_run_signature') != current_run_signature):
                st.warning("Inputs or analysis options changed. Click Compute PDP Analysis to refresh "
                           "all results before interpreting or exporting them.")
                st.caption(PDP_ADVANCED_SECTIONS_NOTE)
                st.stop()

            if 'pdp_results_all' in st.session_state and st.session_state.pdp_results_all:
                # The user's chosen cluster count (kept across recomputations, adjusted visibly if invalid)
                chosen_n_clusters, choice_notes = reconcile_pdp_choices(st.session_state.pdp_config_ids)
                for note in choice_notes:
                    st.info(note)
                st.markdown("### Analysis View Settings")
                if st.session_state.get('pdp_run_settings'):
                    with st.expander("Settings of the completed results", expanded=False):
                        show_pdp_settings(st.session_state.pdp_run_settings)
                        st.caption("Each view below names its variant and the Buffer/Rough values that variant used.")

                # Get available variants from results
                available_keys = list(st.session_state.pdp_results_all.keys())
                
                variant_map = {
                    "fundamental": "Fundamental",
                    "buffer": "Buffer",
                    "rough": "Rough",
                    "buffer_rough": "Buffer + Rough"
                }
                
                # Filter options based on what was computed
                available_options = [variant_map[k] for k in available_keys if k in variant_map]
                variant_map_reverse = {v: k for k, v in variant_map.items()}
            
            # Show results if available
            if st.session_state.pdp_distance_matrix is not None:
                
                # ========================================
                # SECTION 1: BASIC RESULTS
                # ========================================
                with st.expander("Inequality Matrices", expanded=False):
                    # 1. INEQUALITY MATRICES (Fundamental Representation)
                    st.markdown("### Inequality Matrices (Fundamental Representation)", help=f"""
**What you're seeing:**

Each row shows inequality matrices for one configuration at one time window:
- **Left matrix (X dimension)**: Horizontal spatial relationships (left/equal/right)
- **Right matrix (Y dimension)**: Vertical spatial relationships (below/equal/above)

**Matrix dimensions:**
- With {len(selected_objects)} object(s) and window_length={window_length}
- Each matrix is {len(selected_objects) * window_length}×{len(selected_objects) * window_length} (more with buffer or external points)
- Rows/columns labelled "O<object>_T<k>", where T<k> is the k-th timestamp **within the window**; hover shows the input TST

**Order (object-major):**
- Rows and columns are grouped per object, chronologically within each object; the first row is at the top
- **Diagonal blocks** = self-precedence (an object compared with itself over time)
- **Off-diagonal blocks** = mutual precedence (one object compared with another)

**How to read the matrix:**
- Each cell compares its **row point** with its **column point**
- **0 (Green)**: row point < column point (LEFT/BELOW)
- **1 (Yellow)**: equal (for Rough PDP: within the tolerance)
- **2 (Red)**: row point > column point (RIGHT/ABOVE)

**Distance calculation:**
The PDP distance between two configurations is the **sum of differences** across ALL {max(1, max_window_length - window_length + 1)} windows. This visualisation shows one of those windows.
""")
                    
                    # Configuration selector for inequality matrices
                    col_var, col_ineq1, col_ineq2 = st.columns([1, 2, 1])
                    
                    with col_var:
                        ineq_variant_name = st.selectbox(
                            "Variant",
                            available_options,
                            key="pdp_ineq_variant",
                            help="Select which PDP variant to visualise"
                        )
                        active_variant_ineq = variant_map_reverse[ineq_variant_name]

                    with col_ineq1:
                        # Allow selecting multiple configurations
                        configs_to_compare = st.multiselect(
                            "Select configurations",
                            options=st.session_state.pdp_config_ids,
                            default=st.session_state.pdp_config_ids[:min(2, len(st.session_state.pdp_config_ids))],
                            help="View the fundamental inequality matrix representation for selected configurations",
                            key="ineq_matrix_configs"
                        )
                    
                    with col_ineq2:
                        if len(configs_to_compare) > 0:
                            st.metric("Configs selected", len(configs_to_compare))
                            if len(configs_to_compare) > 5:
                                st.warning("Many configs selected - visualisation may be large")
                    
                    if len(configs_to_compare) > 0 and pdp_reference_ui.xy_view_available("Inequality Matrices"):
                        # Get window information first
                        from modules.pdp_analysis import visualize_inequality_matrices
                        
                        # Parameters the completed result of this variant used
                        st.caption(pdp_variant_caption(active_variant_ineq))
                        ineq_params = pdp_run_params(active_variant_ineq)
                        viz_buffer_x, viz_buffer_y = ineq_params['buffer_x'], ineq_params['buffer_y']
                        viz_rough_x, viz_rough_y = ineq_params['rough_x'], ineq_params['rough_y']

                        # External points of the completed results
                        viz_external_points = pdp_run_external() or None
                        
                        window_info = visualize_inequality_matrices(
                            df, configs_to_compare, selected_objects,
                            start_time, end_time,
                            window_length=window_length,
                            buffer_x=viz_buffer_x, buffer_y=viz_buffer_y,
                            rough_x=viz_rough_x, rough_y=viz_rough_y,
                            window_indices=None,  # Get metadata
                            external_points=viz_external_points
                        )
                        
                        # Determine maximum available windows
                        max_available_windows = 0
                        if window_info:
                            max_available_windows = max([info['max_windows'] for info in window_info.values() if info['max_windows'] > 0], default=0)
                        
                        if max_available_windows == 0:
                            st.warning("Not enough timestamps to create windows with the current window_length setting.")
                        else:
                            # Window selection interface
                            st.markdown("**Select Time Windows to Display:**", help=f"""
**Sliding Window Analysis:**

With **window_length = {window_length}**, the PDP distance calculation uses a **sliding window approach** that computes inequality matrices across multiple overlapping time segments.

**Available windows**: {max_available_windows} (Window 0 to Window {max_available_windows-1})

Each window captures a snapshot of spatial relationships at different points in time:

- **Window 0**: First {window_length} timestamp(s)
- **Window 1**: Timestamps starting from the 2nd position
- ... and so on (each window slides by 1 timestamp)

**Tip**: By default, only the first window is shown to avoid overwhelming visualisations. The final PDP distance accumulates differences across **all** windows.
""")
                            
                            col_win1, col_win2 = st.columns([3, 1])
                            
                            with col_win1:
                                # Multi-select for windows
                                available_windows = list(range(max_available_windows))
                                
                                if max_available_windows <= 10:
                                    # For small number of windows, allow full selection
                                    default_windows = [0]  # Default to first window
                                    selected_windows = st.multiselect(
                                        "Choose which time windows to visualise",
                                        options=available_windows,
                                        default=default_windows,
                                        format_func=lambda x: f"Window {x}",
                                        help=f"Select one or more windows from 0 to {max_available_windows-1}",
                                        key="selected_inequality_windows"
                                    )
                                else:
                                    # For many windows, use slider to select range
                                    st.caption(f"Many windows available ({max_available_windows}). Select a range:")
                                    window_range = st.slider(
                                        "Window range",
                                        min_value=0,
                                        max_value=max_available_windows-1,
                                        value=(0, min(2, max_available_windows-1)),
                                        help="Select start and end window indices",
                                        key="inequality_window_range"
                                    )
                                    selected_windows = list(range(window_range[0], window_range[1] + 1))
                                    st.caption(f"Displaying windows: {', '.join([str(w) for w in selected_windows])}")
                            
                            with col_win2:
                                if selected_windows:
                                    st.metric("Windows to show", len(selected_windows))
                                    total_matrices = len(configs_to_compare) * len(selected_windows) * 2
                                    st.caption(f"{total_matrices} matrices total")
                                    if total_matrices > 20:
                                        st.warning("Large visualisation!")
                            
                            matrix_count = len(configs_to_compare) * len(selected_windows) * 2
                            if not selected_windows:
                                st.warning("Please select at least one window to visualise.")
                            elif matrix_count > 24:
                                st.warning("Select fewer configurations or time windows to display at most "
                                           "24 inequality matrices at once. Distances still include every window.")
                            else:
                                # Show active parameters for this variant
                                st.caption(f"**Active variant:** {ineq_variant_name} | Buffer: ({viz_buffer_x}, {viz_buffer_y}) | Rough: ({viz_rough_x}, {viz_rough_y})")
                                
                                # On demand: a collapsed section still runs, and the matrices are by far the
                                # largest figure (sent to and drawn by the browser on every rerun otherwise)
                                show_matrices = st.toggle(
                                    "Show matrices", value=False, key="pdp_show_ineq_matrices",
                                    help="Draws the selected inequality matrices. Off by default because detailed data "
                                         "gives large matrices; the distances are computed either way.")
                                if show_matrices:
                                    # Display inequality matrices for selected configurations and windows
                                    with pdp_view_guard("inequality matrices",
                                                        "Select fewer configurations or windows, or switch "
                                                        "'Show matrices' off and on to try again."):
                                        with st.spinner(f"Building {matrix_count} inequality matrices"):
                                            fig_ineq = visualize_inequality_matrices(
                                                df, configs_to_compare, selected_objects,
                                                start_time, end_time,
                                                window_length=window_length,
                                                buffer_x=viz_buffer_x, buffer_y=viz_buffer_y,
                                                rough_x=viz_rough_x, rough_y=viz_rough_y,
                                                window_indices=selected_windows,
                                                external_points=viz_external_points
                                            )

                                        render_interactive_chart(fig_ineq, caption=None)
                                        show_point_lookup(fig_ineq)
                    
                st.markdown("---")
                
                # 2. DISTANCE MATRIX (Derived from Inequality Matrices)
                st.markdown("### PDP Distance Matrix (Computed from Inequality Matrices)", help="How distances are computed: Each configuration has inequality matrices (X and Y) that capture spatial relationships. The distance between two configurations = number of differing cells in their inequality matrices. Larger distance → more different spatial relationships → more different trajectory patterns.")
                
                # Variant selector for Distance Matrix
                col_dm_var, _ = st.columns([1, 3])
                with col_dm_var:
                    dm_variant_name = st.selectbox(
                        "Variant for Distance Matrix",
                        available_options,
                        key="pdp_dm_variant"
                    )
                    active_variant_dm = variant_map_reverse[dm_variant_name]
                st.caption(pdp_variant_caption(active_variant_dm))

                distance_matrix = st.session_state.pdp_results_all[active_variant_dm]
                config_ids = st.session_state.pdp_config_ids
                n_configs = len(config_ids)
                
                # Option to show normalized distances
                st.markdown("**Display Options:**")
                col_display1, col_display2 = st.columns([1, 2])
                
                with col_display1:
                    # Keep the choice when the checkbox was not drawn (e.g. while results were outdated)
                    if 'pdp_show_normalized' not in st.session_state:
                        st.session_state.pdp_show_normalized = st.session_state.get('_pdp_show_normalized_choice', False)
                    show_normalized = st.checkbox(
                        "Show normalised distances (%)",
                        key="pdp_show_normalized",
                        help="Switches the matrix between raw PDP distances and the same distances as a percentage "
                             "of the analytical maximum. Uses the stored results: nothing is recalculated."
                    )
                    st.session_state._pdp_show_normalized_choice = show_normalized

                # Normalisation context of the completed run (raw distances are reused)
                dm_max_possible = pdp_max_distance(active_variant_dm)
                with col_display2:
                    if show_normalized:
                        st.info(f"Scale: **normalised distance (%)**, {dm_variant_name} result. Raw distance ÷ "
                                f"analytical maximum for this run and variant "
                                f"({format_number(dm_max_possible, 0) if dm_max_possible else 'unavailable'}) × 100. "
                                "Lower = more similar.")
                    else:
                        st.info(f"Scale: **raw PDP distance**, {dm_variant_name} result (number of differing "
                                "inequality-matrix cells). Lower = more similar.")
                st.caption("Explanation, histogram and normalised CSV: **Normalised distances: explanation, "
                           "histogram and CSV**, directly below the matrix.")
                if show_normalized:
                    norm_info = pdp_analysis.compute_distance_normalization_info(
                        distance_matrix, config_ids, **pdp_norm_kwargs(active_variant_dm))
                    display_matrix = norm_info['normalized_matrix']
                    colorbar_title = "Distance (%)"
                    # Fixed scale 0-100% for consistent comparison across matrices
                    color_zmin = 0
                    color_zmax = 100
                else:
                    display_matrix = distance_matrix
                    colorbar_title = "Raw Distance"
                    # Auto scale for raw distances
                    color_zmin = None
                    color_zmax = None
                
                # Provide visualization options for large matrices
                st.markdown("**Visualisation Options:**")
                col_viz_opt1, col_viz_opt2, col_viz_opt3 = st.columns([2, 1, 2])
                
                with col_viz_opt1:
                    if n_configs > 30:
                        show_text = st.checkbox(
                            "Show numeric values in heatmap", 
                            value=False, 
                            key="pdp_show_text",
                            help="Warning: With many configurations, text may be very small or overlap. Use hover for exact values."
                        )
                    else:
                        show_text = st.checkbox(
                            "Show numeric values in heatmap", 
                            value=True, 
                            key="pdp_show_text"
                        )
                
                with col_viz_opt2:
                    # Font size adjustment when text is shown
                    if show_text:
                        # Suggest smaller text for larger matrices
                        default_size = max(4, min(10, 300 // n_configs))
                        text_size = st.slider("Text size", 2, 12, default_size, key="pdp_text_size",
                                            help=f"Suggested: {default_size}pt for {n_configs} configs")
                    else:
                        text_size = 8
                
                with col_viz_opt3:
                    use_binary = st.checkbox("Binary Heatmap", value=False, key="pdp_binary_heatmap")
                    if use_binary:
                        binary_threshold = st.number_input("Threshold", value=5.0, step=0.5, key="pdp_binary_threshold")
                
                # Compute optimal size based on number of configurations
                # Aim for ~10-15 pixels per cell for good readability
                cell_size = max(10, min(30, 600 // n_configs))
                heatmap_size = max(500, min(1200, n_configs * cell_size))
                
                # Prepare heatmap data
                heatmap_z = display_matrix
                heatmap_colorscale = 'Viridis'
                heatmap_zmin = color_zmin
                heatmap_zmax = color_zmax
                heatmap_colorbar = dict(title=colorbar_title)
                
                # DEBUG: Show what values are being passed to the heatmap
                with st.expander("DEBUG: Heatmap Data Info", expanded=False):
                    st.write("**Matrix Statistics:**")
                    st.write(f"- Shape: {display_matrix.shape}")
                    st.write(f"- dtype: {display_matrix.dtype}")
                    st.write(f"- Min value: {np.min(display_matrix):.4f}")
                    st.write(f"- Max value: {np.max(display_matrix):.4f}")
                    st.write(f"- Mean value: {np.mean(display_matrix):.4f}")
                    st.write(f"- Any NaN: {np.any(np.isnan(display_matrix))}")
                    st.write(f"- Any Inf: {np.any(np.isinf(display_matrix))}")
                    st.write("**Sample values (first 3x3):**")
                    st.write(display_matrix[:3, :3] if display_matrix.shape[0] >= 3 else display_matrix)
                    st.write(f"**color_zmin:** {color_zmin}, **color_zmax:** {color_zmax}")
                    st.write(f"**show_normalized:** {show_normalized}")
                
                if use_binary:
                    # Create binary matrix: 0 for <= threshold, 1 for > threshold
                    heatmap_z = np.where(display_matrix > binary_threshold, 1, 0)
                    # Define binary colorscale with hard transition at 0.5
                    # This ensures the legend shows two distinct blocks of color
                    heatmap_colorscale = [[0, 'white'], [0.5, 'white'], [0.5, 'darkblue'], [1, 'darkblue']]
                    heatmap_zmin = 0
                    heatmap_zmax = 1
                    heatmap_colorbar = dict(
                        title=f"Binary (> {binary_threshold})",
                        tickvals=[0.25, 0.75],
                        ticktext=["<= Threshold", "> Threshold"]
                    )

                # Build hover text matrix with pre-formatted strings
                hover_text = []
                for i, row_id in enumerate(config_ids):
                    hover_row = []
                    for j, col_id in enumerate(config_ids):
                        dist_val = display_matrix[i, j]
                        if show_normalized:
                            hover_row.append(f"From: {row_id}<br>To: {col_id}<br>Normalised distance: {dist_val:.2f}%"
                                             f"<br>Raw PDP distance: {distance_matrix[i, j]:g}")
                        else:
                            hover_row.append(f"From: {row_id}<br>To: {col_id}<br>Raw PDP distance: {dist_val:g}")
                    hover_text.append(hover_row)

                # Create heatmap - respect user's choice regardless of matrix size
                if show_text:
                    # With text annotations - user explicitly requested this
                    fig_heatmap = go.Figure(data=go.Heatmap(
                        z=heatmap_z,
                        x=config_ids,
                        y=config_ids,
                        colorscale=heatmap_colorscale,
                        zmin=heatmap_zmin,
                        zmax=heatmap_zmax,
                        text=np.round(display_matrix, 1).astype(str),
                        texttemplate='%{text}',
                        textfont={"size": text_size},
                        colorbar=heatmap_colorbar,
                        hoverinfo='text',
                        hovertext=hover_text
                    ))
                else:
                    # Without text - cleaner visualization, use hover for values
                    fig_heatmap = go.Figure(data=go.Heatmap(
                        z=heatmap_z,
                        x=config_ids,
                        y=config_ids,
                        colorscale=heatmap_colorscale,
                        zmin=heatmap_zmin,
                        zmax=heatmap_zmax,
                        colorbar=heatmap_colorbar,
                        hoverinfo='text',
                        hovertext=hover_text
                    ))
                
                # Smart layout adjustments for axis labels
                if n_configs > 100:
                    # Very large matrices: show every 20th label
                    tick_step = max(1, n_configs // 10)  # ~10 labels total
                    xaxis_config = dict(
                        title="Configuration",
                        tickmode='linear',
                        tick0=0,
                        dtick=tick_step,
                        tickangle=-90,
                        tickfont=dict(size=8)
                    )
                    yaxis_config = dict(
                        title="Configuration",
                        tickmode='linear',
                        tick0=0,
                        dtick=tick_step,
                        tickfont=dict(size=8)
                    )
                elif n_configs > 50:
                    # Large matrices: show every 10th label
                    tick_step = max(1, n_configs // 15)  # ~15 labels total
                    xaxis_config = dict(
                        title="Configuration",
                        tickmode='linear',
                        tick0=0,
                        dtick=tick_step,
                        tickangle=-45,
                        tickfont=dict(size=9)
                    )
                    yaxis_config = dict(
                        title="Configuration",
                        tickmode='linear',
                        tick0=0,
                        dtick=tick_step,
                        tickfont=dict(size=9)
                    )
                elif n_configs > 30:
                    # Medium matrices: show every Nth label
                    tick_step = max(1, n_configs // 20)
                    xaxis_config = dict(
                        title="Configuration",
                        tickmode='linear',
                        tick0=0,
                        dtick=tick_step,
                        tickangle=-45
                    )
                    yaxis_config = dict(
                        title="Configuration",
                        tickmode='linear',
                        tick0=0,
                        dtick=tick_step
                    )
                else:
                    # Small matrices: show all labels
                    xaxis_config = dict(
                        title="Configuration",
                        tickangle=-45 if n_configs > 15 else 0
                    )
                    yaxis_config = dict(title="Configuration")
                
                # Create title indicating distance type
                distance_type = "Normalised (%)" if show_normalized else "Raw"
                
                fig_heatmap.update_layout(
                    title=f"PDP Distance Matrix - {distance_type} ({active_variant_dm}) - {n_configs} configurations",
                    xaxis=xaxis_config,
                    yaxis=yaxis_config,
                    width=heatmap_size,
                    height=heatmap_size
                )
                
                render_interactive_chart(fig_heatmap, caption="") 

                # ========================================
                # DISTANCE NORMALIZATION & DISTRIBUTION
                # ========================================
                with st.expander("Normalised distances: explanation, histogram and CSV", expanded=False):
                    st.caption(pdp_variant_caption(active_variant_dm) + " (the variant chosen for the matrix above).")

                    # Display formula
                    st.markdown("### Normalisation Formula")
                    st.latex(r"\text{Normalised Distance} = \frac{\text{Raw Distance}}{\text{Max Possible Distance}} \times 100")
                    
                    # Compute normalization info with the completed run's parameters for this variant
                    norm_info = pdp_analysis.compute_distance_normalization_info(
                        distance_matrix, config_ids, **pdp_norm_kwargs(active_variant_dm))

                    col_formula1, col_formula2 = st.columns(2)
                    with col_formula1:
                        st.metric("Max Possible Distance",
                                  format_number(norm_info['max_possible_distance'], 1)
                                  if norm_info['max_possible_distance'] else "unavailable")
                    with col_formula2:
                        st.info("Analytical maximum for this run and variant: selected objects, window length, "
                                "number of windows, Buffer expansion and external points. It is not the largest "
                                "distance observed.")
                    
                    # Example calculation
                    st.markdown("### Example Calculation")
                    example = norm_info['example_calculation']
                    
                    st.markdown(f"""
                    **Comparing {example['config_a']} and {example['config_b']}:**
                    
                    - Raw Distance: **{format_number(example['raw_distance'], 2)}**
                    - Max Possible: **{format_number(example['max_possible'], 2)}**
                    - Calculation: `{example['formula']}`
                    - **Result: {format_number(example['normalized_distance'], 2)}%** difference
                    
                    *Interpretation: These configurations differ by {format_number(example['normalized_distance'], 1)}% of the maximum possible difference.*
                    """)
                    
                    # Statistics comparison
                    st.markdown("### Distance Statistics")
                    
                    col_stats1, col_stats2 = st.columns(2)
                    
                    with col_stats1:
                        st.markdown("**Raw Distances:**")
                        raw_stats = norm_info['stats']['raw']
                        st.dataframe({
                            'Metric': ['Mean', 'Median', 'Std Dev', 'Min', 'Max', 'Q25', 'Q75'],
                            'Value': [
                                format_number(raw_stats['mean'], 2),
                                format_number(raw_stats['median'], 2),
                                format_number(raw_stats['std'], 2),
                                format_number(raw_stats['min'], 2),
                                format_number(raw_stats['max'], 2),
                                format_number(raw_stats['q25'], 2),
                                format_number(raw_stats['q75'], 2)
                            ]
                        }, hide_index=True, use_container_width=True)
                    
                    with col_stats2:
                        st.markdown("**Normalised Distances (0-100):**")
                        norm_stats = norm_info['stats']['normalized']
                        st.dataframe({
                            'Metric': ['Mean', 'Median', 'Std Dev', 'Min', 'Max', 'Q25', 'Q75'],
                            'Value': [
                                f"{format_number(norm_stats['mean'], 2)}%",
                                f"{format_number(norm_stats['median'], 2)}%",
                                f"{format_number(norm_stats['std'], 2)}%",
                                f"{format_number(norm_stats['min'], 2)}%",
                                f"{format_number(norm_stats['max'], 2)}%",
                                f"{format_number(norm_stats['q25'], 2)}%",
                                f"{format_number(norm_stats['q75'], 2)}%"
                            ]
                        }, hide_index=True, use_container_width=True)
                    
                    # Distribution histogram
                    st.markdown("### Distance Distribution")
                    
                    show_normalized_hist = st.radio(
                        "Show distances as:",
                        options=["Normalised (0-100)", "Raw"],
                        horizontal=True,
                        key="pdp_hist_type"
                    )
                    
                    fig_hist = pdp_analysis.create_distance_distribution_plot(
                        norm_info['histogram_data'],
                        show_normalized=(show_normalized_hist == "Normalised (0-100)"),
                        variant_label=dm_variant_name
                    )
                    
                    render_interactive_chart(fig_hist)
                    
                    st.caption("""
                    **Tip**: The distribution shape reveals dataset characteristics:
                    - **Uniform spread**: Configurations vary gradually
                    - **Bimodal (two peaks)**: Two distinct groups of configurations
                    - **Skewed right**: Most configs similar, few outliers very different
                    """)
                    
                    # Download normalized distances
                    st.markdown("### Download Data")
                    
                    # Create DataFrame with both raw and normalized
                    export_data = []
                    for i in range(len(config_ids)):
                        for j in range(i+1, len(config_ids)):
                            export_data.append({
                                'Variant': dm_variant_name,
                                'Config_A': config_ids[i],
                                'Config_B': config_ids[j],
                                'Raw_Distance': distance_matrix[i, j],
                                'Normalized_Distance': norm_info['normalized_matrix'][i, j],
                                'Normalized_%': f"{norm_info['normalized_matrix'][i, j]:.2f}%"
                            })
                    
                    export_df = pd.DataFrame(export_data)
                    csv_export = export_df.to_csv(index=False)
                    
                    st.download_button(
                        label="Download Normalised Distances (CSV)",
                        data=csv_export,
                        file_name=f"pdp_normalized_distances_{active_variant_dm}.csv",
                        mime="text/csv",
                        help=f"Unique configuration pairs of the {dm_variant_name} result: raw distance, unrounded "
                             "normalised distance and a formatted percentage"
                    )
                        
                # Use reusable configuration selector component
                selected_configs_inspect = configuration_selector(
                    config_ids=config_ids,
                    key_prefix="pdp_matrix_inspect",
                    default_configs=[],
                    max_selections=5,
                    label="Select configurations to visualise",
                    help_text="Choose configurations from the distance matrix to see their actual trajectories",
                    show_metrics=True
                )
                
                # Visualize selected configurations
                if len(selected_configs_inspect) > 0:
                    st.markdown("---")
                    
                    # Show distance information if 2+ configs selected
                    if len(selected_configs_inspect) >= 2:
                        st.markdown("**Pairwise Distances Between Selected Configurations:**")
                        
                        dist_pairs = pdp_pair_rows(config_ids, distance_matrix, dm_max_possible,
                                                   selected_configs_inspect)
                        if dist_pairs:
                            dist_df = pd.DataFrame(dist_pairs)
                            st.dataframe(dist_df, use_container_width=True, hide_index=True)
                            st.caption(PDP_COMPLEMENT_NOTE)
                    
                    # Plot trajectories
                    st.markdown("**Trajectory Visualisation:**")
                    
                    # Get objects from global selection if available
                    if 'shared_selected_objects' in st.session_state and st.session_state.shared_selected_objects:
                        inspect_objects = st.session_state.shared_selected_objects
                    else:
                        inspect_objects = selected_objects
                    
                    fig_inspect = pdp_analysis.plot_trajectory_comparison(
                        df=st.session_state.data,
                        config_ids=config_ids,
                        selected_configs=selected_configs_inspect,
                        start_time=start_time,
                        end_time=end_time,
                        selected_objects=inspect_objects,
                        # Partition of THIS view's variant (distance matrix variant), chosen count
                        cluster_labels=pdp_partition(active_variant_dm, chosen_n_clusters),
                        distance_matrix=distance_matrix,
                        max_possible_distance=dm_max_possible,
                        show_buffers=False,
                        buffer_size=0.5,
                        show_rough=False,
                        rough_x=0.3,
                        rough_y=0.3,
                        show_court=(st.session_state.court_type == 'Tennis')
                    )
                    
                    # Create a unique key based on selections to force chart recreation
                    chart_key = f"pdp_inspect_chart_{'-'.join(map(str, selected_configs_inspect))}_{'-'.join(map(str, inspect_objects))}"
                    
                    render_interactive_chart(fig_inspect, 
                                           caption=f"Showing {len(selected_configs_inspect)} configuration(s) | " +
                                                  f"Time: {format_tst(start_time)} - {format_tst(end_time)}",
                                           key=chart_key)
                    
                    # Interpretation help
                    with st.expander("How to interpret this visualisation"):
                        st.markdown("""
                        **What you're seeing:**
                        - Each colour represents a different configuration
                        - Trajectories show the movement paths of all selected objects
                        - Start points: circles, end points: squares
                        
                        **Compare with the distance matrix:**
                        - **Small distances** → Similar trajectory patterns (paths overlap or follow similar patterns)
                        - **Large distances** → Very different trajectory patterns (paths diverge significantly)
                        
                        **Tips:**
                        - Hover over points to see configuration, object, and timestamp details
                        - Use the quick selection buttons to explore interesting patterns
                        - Compare 2-3 configurations to understand what causes high/low distances
                        """)
                
                # Summary statistics
                st.markdown("---")
                st.markdown("**Distance Matrix Statistics:**")
                col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
                with col_stat1:
                    st.metric("Matrix Size", f"{n_configs}×{n_configs}")
                with col_stat2:
                    # Get upper triangle (exclude diagonal)
                    triu_indices = np.triu_indices_from(distance_matrix, k=1)
                    distances = distance_matrix[triu_indices]
                    st.metric("Mean raw distance", format_number(np.mean(distances), 1))
                with col_stat3:
                    st.metric("Min raw distance", format_number(np.min(distances), 1))
                with col_stat4:
                    st.metric("Max raw distance", format_number(np.max(distances), 1))
                
                # End of Basic Results expander
                
                # ========================================
                # SECTION 2: CLUSTERING & PROJECTION
                # ========================================
                with st.expander("Clustering & Projection (Dendrogram, MDS, Trajectory Comparison)", expanded=False):
                    
                    # Variant selector for Clustering
                    col_clust_var, _ = st.columns([1, 3])
                    with col_clust_var:
                        clust_variant_name = st.selectbox(
                            "Variant for Clustering",
                            available_options,
                            key="pdp_clust_variant"
                        )
                        active_variant_clust = variant_map_reverse[clust_variant_name]
                    st.caption(pdp_variant_caption(active_variant_clust))

                    # Get matrix for this variant
                    clust_distance_matrix = st.session_state.pdp_results_all[active_variant_clust]
                    
                    # Compute initial clustering for this variant (to get linkage matrix)
                    # We use a default N (optimal) to generate the linkage matrix
                    optimal_n_clust = pdp_analysis.detect_optimal_clusters(clust_distance_matrix)
                    
                    # Perform clustering to get linkage matrix
                    # Note: We don't strictly need labels yet, just linkage for dendrogram
                    _, linkage_matrix_clust = pdp_analysis.perform_hierarchical_clustering(
                        clust_distance_matrix, optimal_n_clust
                    )

                    # Dendrogram
                    st.caption("Average linkage: the dendrogram and cluster assignments use the same hierarchy.")
                    st.markdown("### Hierarchical Clustering Dendrogram", help="**How to read the dendrogram:**\n\n• Height of branches indicates the distance between clusters (higher = more different)\n\n• Different colours represent different clusters automatically identified by the algorithm\n\n• Configurations connected at lower heights are more similar\n\n• The x-axis shows each configuration label")
                    
                    if linkage_matrix_clust is not None:
                        # Colour/cut the dendrogram at the user's chosen count (not the recommendation)
                        current_n = chosen_n_clusters

                        with pdp_view_guard("dendrogram", "Try changing the number of clusters, or reload the page."):
                            fig_dend = pdp_analysis.create_interactive_dendrogram(
                                linkage_matrix_clust,
                                config_ids,
                                clust_distance_matrix,
                                current_n
                            )
                            render_interactive_chart(fig_dend)
                        
                        # Cluster selection
                        st.markdown("---")
                        st.subheader("Cluster Assignment")
                        
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            max_clusters = min(10, len(config_ids))
                            # Ensure min < max for the slider
                            if max_clusters <= 2:
                                n_clusters = max_clusters
                                st.info(f"Number of clusters fixed at {n_clusters} (too few configurations for slider)")
                            else:
                                n_clusters = st.slider(
                                    "Number of clusters",
                                    min_value=2,
                                    max_value=max_clusters,
                                    **widget_default("pdp_n_clusters", chosen_n_clusters),
                                    key="pdp_n_clusters",
                                    help="Your choice controls the table, dendrogram cut, MDS colours, "
                                         "cluster-based selections and the cluster export."
                                )

                            # The chosen count is shared by all cluster-based views and the export
                            st.session_state.pdp_current_n = n_clusters
                            st.session_state.pdp_chosen_n_clusters = n_clusters
                            chosen_n_clusters = n_clusters

                            cluster_labels_clust = pdp_partition(active_variant_clust, n_clusters)
                            st.session_state.pdp_cluster_labels = cluster_labels_clust
                            st.caption(f"Partition for variant **{clust_variant_name}** with {n_clusters} clusters.")
                        
                        with col2:
                            st.metric("Optimal Clusters", optimal_n_clust, help="Recommended number of clusters detected using the Elbow Method. This analyses within-cluster distances for k=2 to k=10, finds the 'elbow point' where adding more clusters yields diminishing returns, and validates with silhouette scores. Use this as a starting point - you can adjust manually based on your domain knowledge.")
                        
                        # Show cluster assignments
                        if cluster_labels_clust is not None:
                            cluster_df = pd.DataFrame({
                                'Configuration': config_ids,
                                'Cluster': cluster_labels_clust
                            })
                            
                            st.dataframe(
                                cluster_df.sort_values('Cluster'),
                                use_container_width=True,
                                hide_index=True
                            )
                            
                            # Cluster statistics
                            st.markdown("**Cluster Sizes:**")
                            cluster_counts = pd.Series(cluster_labels_clust).value_counts().sort_index()
                            cols = st.columns(min(5, len(cluster_counts)))
                            for i, (cluster_id, count) in enumerate(cluster_counts.items()):
                                with cols[i % len(cols)]:
                                    st.metric(f"Cluster {cluster_id}", count)
                    
                    # MDS Visualization
                    st.markdown("---")
                    st.markdown("### MDS Projection", help="""Multidimensional Scaling (MDS) visualisation:
                    • Reduces high-dimensional distance matrix to 2D or 3D for easy visualisation
                    • Closer points = more similar configurations
                    • Further apart = more different configurations
                    • Colours represent cluster assignments
                    • Stress metric: measures how well the low-dimensional representation preserves distances (lower is better)""")
                    # Dimension selector
                    mds_dims = st.radio(
                        "Select MDS dimensions:",
                        options=[2, 3],
                        index=0,
                        horizontal=True,
                        help="Choose between 2D (easier to read) or 3D (more detail) visualisation"
                    )
                    
                    if cluster_labels_clust is not None:
                        if mds_dims == 2:
                            # 2D MDS
                            fig_mds = None
                            with pdp_view_guard("2D MDS projection", "Try the 3D projection, or select 2D again to retry."):
                                with st.spinner("Building the 2D MDS projection"):
                                    fig_mds, stress = pdp_analysis.create_mds_visualization(
                                        clust_distance_matrix,
                                        config_ids,
                                        cluster_labels_clust
                                    )
                            if fig_mds is not None:
                                render_interactive_chart(fig_mds)

                                # Show stress interpretation
                                with st.expander("Understanding the Stress Value"):
                                    st.markdown(f"""
                                    **Current Stress: {stress:.2f}**

                                    The stress value indicates how well the 2D projection preserves the original distances:
                                    - **< 0.05**: Excellent representation
                                    - **0.05 - 0.10**: Good representation
                                    - **0.10 - 0.20**: Fair representation
                                    - **> 0.20**: Poor representation (consider using 3D or more clusters)

                                    Lower stress means the 2D visualisation more accurately represents the true distances between configurations.
                                    """)
                        else:
                            # 3D MDS
                            fig_mds_3d = None
                            with pdp_view_guard("3D MDS projection", "Try the 2D projection, or select 3D again to retry."):
                                with st.spinner("Building the 3D MDS projection"):
                                    fig_mds_3d, stress = pdp_analysis.create_mds_visualization_3d(
                                        clust_distance_matrix,
                                        config_ids,
                                        cluster_labels_clust
                                    )
                            if fig_mds_3d is not None:
                                render_interactive_chart(fig_mds_3d)

                                st.success(f"**Tip**: Use your mouse to rotate, zoom, and explore the 3D space! Stress: {stress:.2f}")

                                # Show stress interpretation
                                with st.expander("Understanding the Stress Value"):
                                    st.markdown(f"""
                                    **Current Stress: {stress:.2f}**

                                    The stress value indicates how well the 3D projection preserves the original distances:
                                    - **< 0.05**: Excellent representation
                                    - **0.05 - 0.10**: Good representation
                                    - **0.10 - 0.20**: Fair representation
                                    - **> 0.20**: Poor representation

                                    3D projections typically have lower stress than 2D, providing a more accurate representation of configuration similarities.
                                    """)
                    
                    
                    # Top-K Similar Configurations
                    st.markdown("---")
                    st.markdown('### Find Similar Configurations',
                                help='Find configurations most similar to a selected one:  \n  \n• Select a target configuration  \n• View the K most similar configurations ranked by PDP distance  \n• Lower distance = more similar movement patterns')
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        target_config = st.selectbox(
                            "Select target configuration",
                            config_ids,
                            key="pdp_target_config"
                        )
                        st.session_state.pdp_chosen_target = target_config
                    
                    with col2:
                        max_k = len(config_ids) - 1  # Maximum is all other configurations
                        if max_k <= 1:
                            k_similar = max(1, max_k)
                            st.info(f"K fixed at {k_similar} (only {len(config_ids)} configurations available)")
                        else:
                            k_similar = st.slider(
                                "Number of similar configs (K)",
                                min_value=1,
                                max_value=max_k,
                                **widget_default("pdp_k_similar", min(5, max_k)),
                                key="pdp_k_similar"
                            )
                            st.session_state.pdp_chosen_k = k_similar
                    
                    if target_config:
                        similar_configs = pdp_analysis.find_top_k_similar(
                            clust_distance_matrix,
                            config_ids,
                            target_config,
                            k=k_similar
                        )
                        
                        st.markdown(f"**Top {k_similar} configurations most similar to `{target_config}`** "
                                    f"(variant {clust_variant_name}):")
                        
                        similar_df = pd.DataFrame(similar_configs, columns=['Configuration', 'PDP Distance'])
                        similar_df['Rank'] = range(1, len(similar_df) + 1)
                        similar_df = similar_df[['Rank', 'Configuration', 'PDP Distance']]
                        
                        st.dataframe(similar_df, use_container_width=True, hide_index=True)
                        
                        # Visualize on bar chart
                        fig_topk = go.Figure(data=[
                            go.Bar(
                                x=similar_df['Configuration'],
                                y=similar_df['PDP Distance'],
                                marker_color='lightblue',
                                text=similar_df['PDP Distance'],
                                textposition='outside'
                            )
                        ])
                    
                        
                        fig_topk.update_layout(
                            title=f"PDP Distances from {target_config}",
                            xaxis_title="Configuration",
                            yaxis_title="PDP Distance",
                            height=400
                        )
                        
                        render_interactive_chart(fig_topk, caption="Lower distance = more similar")
                    
                    # ===============================================================
                    # FINE-GRAINED PINPOINT DIFFERENCES
                    # ===============================================================
                    st.markdown("---")
                    st.markdown('### Fine-Grained Pinpoint Differences',
                                help='Compare exactly two configurations to see WHERE they differ:  \n  \n• Red lines connect object positions where inequality matrices differ  \n• Thicker lines = larger differences  \n• See the exact matrix cells that contribute to the PDP distance')
                    
                    # Configuration selection - exactly 2
                    col_fg1, col_fg2 = st.columns(2)
                    
                    with col_fg1:
                        fg_config1 = st.selectbox(
                            "First configuration",
                            options=config_ids,
                            index=0,
                            key="fg_config1",
                            help="Select the first configuration to compare"
                        )
                    
                    with col_fg2:
                        # Filter out first config from options
                        other_configs = [c for c in config_ids if c != fg_config1]
                        fg_config2 = st.selectbox(
                            "Second configuration",
                            options=other_configs,
                            index=0 if other_configs else None,
                            key="fg_config2",
                            help="Select the second configuration to compare"
                        )
                    
                    # Show which variant/settings are being used
                    st.info(f"**Using the completed settings of the** {pdp_variant_caption(active_variant_clust)}")

                    show_fine_grained = st.checkbox(
                        "Compute fine-grained differences", value=False,
                        help="Optional detailed diagnostic. Leave off while comparing distances or rankings.",
                        key="pdp_show_fine_grained")
                    if (show_fine_grained and fg_config1 and fg_config2 and fg_config1 != fg_config2 and
                            pdp_reference_ui.xy_view_available("fine-grained difference view")):
                        # Parameters the completed result of this variant used
                        fg_params = pdp_run_params(active_variant_clust)
                        fg_buffer_x, fg_buffer_y = fg_params['buffer_x'], fg_params['buffer_y']
                        fg_rough_x, fg_rough_y = fg_params['rough_x'], fg_params['rough_y']

                        # External points of the completed results
                        fg_external_points = pdp_run_external() or None
                        
                        # Compute and visualize differences
                        fig_diff = None
                        with pdp_view_guard(f"fine-grained differences for {fg_config1} vs {fg_config2}",
                                            "Choose another pair or a shorter time range, or switch the "
                                            "checkbox off and on to try again."):
                            with st.spinner(f"Computing fine-grained differences for {fg_config1} vs {fg_config2}"):
                                fig_diff, diff_result, diff_summary = pdp_analysis.create_difference_visualization(
                                    df, fg_config1, fg_config2, selected_objects,
                                    start_time, end_time, window_length,
                                    fg_buffer_x, fg_buffer_y, fg_rough_x, fg_rough_y,
                                    fg_external_points,
                                    show_court=(st.session_state.court_type == 'Tennis')
                                )
                        
                        if fig_diff is not None:
                            # Show summary metrics
                            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                            with col_m1:
                                st.metric("Total Differences", int(diff_summary.get('total_cell_differences', 0)))
                            with col_m2:
                                st.metric("Windows with Diffs", f"{diff_summary.get('windows_with_differences', 0)}/{diff_summary.get('n_windows', 0)}")
                            with col_m3:
                                st.metric("Position Pairs", diff_summary.get('position_differences', 0))
                            with col_m4:
                                max_win = diff_summary.get('max_difference_window')
                                st.metric("Max Diff Window", f"W{max_win}" if max_win is not None else "N/A")
                            
                            # Show the side-by-side difference visualization
                            st.markdown("#### Trajectory Comparison with Difference Lines")
                            st.markdown("**Red lines** connect positions where the inequality matrices differ. **Thicker lines** = larger differences.")
                            n_pairs = diff_summary.get('position_differences', 0)
                            n_drawn = diff_summary.get('drawn_position_differences', n_pairs)
                            if n_drawn < n_pairs:
                                st.caption(f"Showing the {n_drawn} strongest of {n_pairs:,} differing position pairs, "
                                           "to keep the figure responsive. The metrics above count all of them.")
                            render_interactive_chart(fig_diff)
                            
                            # Show detailed matrices in an expander
                            with st.expander("View Inequality Matrices", expanded=False):
                                st.caption("**Inequality matrices:** green (0) = row point is left of/below the column point; "
                                           "yellow (1) = equal within the tolerance; red (2) = row point is right of/above the column point.  \n"
                                           "**Difference matrices (|difference|):** light blue (0) = same relation in both configurations; "
                                           "light orange (1) = adjacent relation; dark orange (2) = opposite relation.  \n"
                                           "Order: grouped per object, first row at the top; diagonal blocks = self-precedence, "
                                           "off-diagonal blocks = mutual precedence.")
                                # Allow selecting which windows to show
                                n_windows = diff_summary.get('n_windows', 1)
                                if n_windows > 1:
                                    selected_windows_fg = st.multiselect(
                                        "Select windows to display",
                                        options=list(range(n_windows)),
                                        default=[0],
                                        key="fg_windows_select",
                                        help="Choose which time windows to show matrices for"
                                    )
                                else:
                                    selected_windows_fg = [0]
                                
                                if selected_windows_fg and diff_result:
                                    fig_matrices = pdp_analysis.create_difference_matrices_figure(
                                        diff_result, fg_config1, fg_config2, selected_windows_fg
                                    )
                                    if fig_matrices:
                                        render_interactive_chart(fig_matrices)
                                        show_point_lookup(fig_matrices)
                            
                            # Show difference by window chart
                            if diff_summary.get('difference_by_window'):
                                with st.expander("Difference by Window", expanded=False):
                                    win_df = pd.DataFrame(diff_summary['difference_by_window'])
                                    # Convert window index to string to force categorical x-axis
                                    window_labels = [f"W{w}" for w in win_df['window']]
                                    fig_by_window = go.Figure(data=[
                                        go.Bar(
                                            x=window_labels,
                                            y=win_df['total_diff'],
                                            marker_color=['red' if d > 0 else 'green' for d in win_df['total_diff']],
                                            text=win_df['total_diff'],
                                            textposition='outside'
                                        )
                                    ])
                                    fig_by_window.update_layout(
                                        title="Total Difference per Time Window",
                                        xaxis_title="Window",
                                        yaxis_title="Sum of Absolute Differences",
                                        xaxis_type='category',
                                        height=300
                                    )
                                    render_interactive_chart(fig_by_window)
                        else:
                            st.warning("Could not compute differences. Make sure both configurations have comparable data.")
                    else:
                        st.info("Select two different configurations above to compare them.")
                    
                    # ===============================================================
                    # TRAJECTORY COMPARISON VISUALIZATION
                    # ===============================================================
                    st.markdown("---")
                    st.markdown('### Trajectory Comparison',
                                help='Visualise and compare actual trajectories:  \n  \n• Select configurations to overlay their movement patterns  \n• Compare similar or dissimilar configurations side-by-side  \n• Start points marked with circles, end points with squares')
                    
                    col_traj1, col_traj2 = st.columns([1, 1])
                    
                    with col_traj1:
                        # One shared selection (key pdp_viz_configs) for the field, chart and table. Quick
                        # buttons and the slider change it in callbacks, i.e. before the field is drawn.
                        # Keep it valid for the current results and remember it while the section is not
                        # drawn (e.g. while results are outdated).
                        stored_viz = st.session_state.get('pdp_viz_configs',
                                                          st.session_state.get('_pdp_viz_configs_choice'))
                        wanted_viz = (list(config_ids[:min(2, len(config_ids))]) if stored_viz is None
                                      else [c for c in stored_viz if c in config_ids][:5])
                        if st.session_state.get('pdp_viz_configs') != wanted_viz:
                            st.session_state.pdp_viz_configs = wanted_viz

                        def select_first_n():
                            st.session_state.pdp_viz_configs = list(config_ids[:st.session_state.pdp_viz_n])

                        # Configuration selection
                        if st.session_state.get('pdp_viz_n', 2) > min(5, len(config_ids)):
                            st.session_state.pdp_viz_n = min(5, len(config_ids))
                        st.slider(
                            "Number of configurations to compare",
                            min_value=1,
                            max_value=min(5, len(config_ids)),
                            **widget_default("pdp_viz_n", min(2, len(config_ids))),
                            key="pdp_viz_n",
                            on_change=select_first_n,
                            help="Selects this many configurations from the start of the list"
                        )

                        selected_configs_viz = st.multiselect(
                            "Select configurations to visualise",
                            options=config_ids,
                            key="pdp_viz_configs",
                            max_selections=5,
                            help="Choose configurations to compare their trajectories. The quick-selection "
                                 "buttons below fill this field; you can then change it."
                        )
                        st.session_state._pdp_viz_configs_choice = list(selected_configs_viz)
                    
                    with col_traj2:
                        # Object selection - respect global selection from data selection interface
                        # Get objects from global selection if available
                        if 'shared_selected_objects' in st.session_state and st.session_state.shared_selected_objects:
                            globally_selected_objects = st.session_state.shared_selected_objects
                        else:
                            globally_selected_objects = sorted(st.session_state.data['obj'].unique())
                        
                        show_all_objects = st.checkbox(
                            "Show all globally selected objects",
                            value=True,
                            help="Uncheck to further filter the objects selected in 'Data Selection Interface'"
                        )
                        
                        if not show_all_objects:
                            selected_objects_viz = st.multiselect(
                                "Select objects to show",
                                options=globally_selected_objects,
                                default=globally_selected_objects[:3] if len(globally_selected_objects) > 0 else [],
                                help="Choose which moving objects to display (from globally selected objects)"
                            )
                        else:
                            selected_objects_viz = globally_selected_objects  # Use global selection, not all objects
                    
                    # Info about object selection
                    if 'shared_selected_objects' in st.session_state and st.session_state.shared_selected_objects:
                        st.info(f"Using {len(globally_selected_objects)} object(s) from **Data Selection Interface**. To change, go to the sidebar.")
                    else:
                        st.warning("No objects selected in **Data Selection Interface**. All objects from dataset will be used.")
                    
                    # Quick selection buttons with customizable parameters
                    # Cluster-based selection and the comparison below use this section's variant and the
                    # chosen partition (never labels from another variant or run)
                    section_cluster_labels = cluster_labels_clust
                    st.markdown("**Quick Selection:**")
                    st.caption("Use these buttons to automatically select interesting configuration pairs for comparison")
                    
                    # Parameter settings row
                    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
                    with col_p1:
                        n_top_similar = st.number_input("Top N similar", min_value=2, max_value=min(10, len(config_ids)), 
                                                       value=2, step=1, key="pdp_n_top_similar",
                                                       help="Number of most similar configurations to select")
                    with col_p2:
                        n_top_dissimilar = st.number_input("Top N dissimilar", min_value=2, max_value=min(10, len(config_ids)), 
                                                           value=2, step=1, key="pdp_n_top_dissimilar",
                                                           help="Number of most dissimilar configurations to select")
                    with col_p3:
                        if section_cluster_labels is not None:
                            n_clusters = len(set(section_cluster_labels))
                            if st.session_state.get('pdp_n_centroids', 1) > n_clusters:
                                st.session_state.pdp_n_centroids = n_clusters   # fewer clusters chosen
                            n_centroids = st.number_input("N centroids", min_value=1, max_value=n_clusters,
                                                         **widget_default("pdp_n_centroids", min(3, n_clusters)),
                                                         step=1, key="pdp_n_centroids",
                                                         help=f"Representatives from the {n_clusters} clusters of variant "
                                                              f"{clust_variant_name} (your chosen count)")
                        else:
                            st.text("(assign clusters first)")
                            n_centroids = 3
                    with col_p4:
                        max_random = min(10, len(config_ids))
                        n_random = st.number_input("N random", min_value=1, max_value=max_random, 
                                                  value=min(3, max_random), step=1, key="pdp_n_random",
                                                  help="Number of random configurations to select")
                    
                    # Quick choices write the shared field selection in callbacks (they run before the next
                    # rerun, so the field and the chart always show the same configurations). They use this
                    # section's variant (clust_distance_matrix).
                    def quick_pick_by_distance(n, most_similar):
                        if len(config_ids) < n:
                            return
                        # Collect configs from the closest (or farthest) unique pairs
                        distances_with_pairs = sorted(
                            ((clust_distance_matrix[i, j], i, j) for i in range(len(config_ids))
                             for j in range(i + 1, len(config_ids))), reverse=not most_similar)
                        selected_indices = set()
                        for dist, i, j in distances_with_pairs:
                            selected_indices.add(i)
                            selected_indices.add(j)
                            if len(selected_indices) >= n:
                                break
                        selected_indices = sorted(selected_indices)[:n]
                        st.session_state.pdp_viz_configs = [config_ids[idx] for idx in selected_indices]
                        avg_dist = np.mean([clust_distance_matrix[i, j] for i in selected_indices
                                            for j in selected_indices if i < j])
                        st.session_state._pdp_viz_note = (f"Selected {len(selected_indices)} most "
                                                          f"{'similar' if most_similar else 'dissimilar'} configs "
                                                          f"(avg raw distance: {avg_dist:.2f})")

                    def quick_pick_centroids():
                        # One config per cluster: the one with the smallest mean distance to its cluster
                        unique_clusters = sorted(set(section_cluster_labels))
                        centroid_configs = []
                        for cluster_id in unique_clusters[:min(n_centroids, len(unique_clusters))]:
                            cluster_indices = [i for i, c in enumerate(section_cluster_labels) if c == cluster_id]
                            cluster_distances = clust_distance_matrix[np.ix_(cluster_indices, cluster_indices)]
                            centroid_configs.append(config_ids[cluster_indices[np.argmin(cluster_distances.mean(axis=1))]])
                        st.session_state.pdp_viz_configs = centroid_configs
                        st.session_state._pdp_viz_note = (f"Selected {len(centroid_configs)} cluster centroids from "
                                                          f"{len(centroid_configs)} different clusters")

                    def quick_pick_random():
                        import random
                        random_selection = random.sample(list(config_ids), min(n_random, len(config_ids)))
                        st.session_state.pdp_viz_configs = random_selection
                        st.session_state._pdp_viz_note = f"Randomly selected {len(random_selection)} configurations"

                    # Button row
                    col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)

                    with col_btn1:
                        st.button("Top Similar", use_container_width=True,
                                  on_click=quick_pick_by_distance, args=(n_top_similar, True),
                                  help=f"Select the {n_top_similar} configurations with smallest PDP distances (most similar trajectories)")

                    with col_btn2:
                        st.button("Top Dissimilar", use_container_width=True,
                                  on_click=quick_pick_by_distance, args=(n_top_dissimilar, False),
                                  help=f"Select the {n_top_dissimilar} configurations with largest PDP distances (most different trajectories)")

                    with col_btn3:
                        if section_cluster_labels is not None:
                            st.button("Cluster Centroids", use_container_width=True, on_click=quick_pick_centroids,
                                      help=f"Select {n_centroids} representative configurations from different clusters")

                    with col_btn4:
                        st.button("Random Sample", use_container_width=True, on_click=quick_pick_random,
                                  help=f"Randomly select {n_random} configurations for comparison")

                    quick_note = st.session_state.pop('_pdp_viz_note', None)
                    if quick_note:
                        st.success(quick_note + ". You can change the selection in the field above.")

                    # Visualization options for buffer and rough zones
                    st.markdown("---")
                    st.markdown("**Advanced Visualisation Options:**")
                    st.caption(f"Overlays show only what the **{clust_variant_name}** result above used. "
                               "Values entered for variants that were not computed are not drawn.")

                    # Settings used by the displayed variant's completed result (not pending fields)
                    clust_params = pdp_run_params(active_variant_clust)
                    traj_buffer_x, traj_buffer_y = clust_params['buffer_x'], clust_params['buffer_y']
                    traj_rough_x, traj_rough_y = clust_params['rough_x'], clust_params['rough_y']
                    viz_external_points = pdp_run_external()
                    has_buffer = traj_buffer_x > 0 or traj_buffer_y > 0
                    has_rough = traj_rough_x > 0 or traj_rough_y > 0

                    col_viz1, col_viz2, col_viz3 = st.columns(3)

                    with col_viz1:
                        st.markdown("**Buffer Points (Data Expansion)**")
                        show_buffers = st.checkbox("Show buffer points", **widget_default("pdp_show_buffers", has_buffer),
                                                  key="pdp_show_buffers", disabled=not has_buffer,
                                                  help="Buffer ADDS extra data points around each original point at cardinal directions (left/right/up/down)")
                        st.caption(f"Used: Buffer X = {traj_buffer_x:g} m, Buffer Y = {traj_buffer_y:g} m" if has_buffer
                                   else f"Not used by the {clust_variant_name} result.")

                    with col_viz2:
                        st.markdown("**Rough Tolerance (Comparison Zone)**")
                        show_rough = st.checkbox("Show rough zones", **widget_default("pdp_show_rough", has_rough),
                                                key="pdp_show_rough", disabled=not has_rough,
                                                help="Rough defines a TOLERANCE ZONE (rectangle) where points are considered 'approximately equal' in comparisons")
                        st.caption(f"Used: Rough X = {traj_rough_x:g} m, Rough Y = {traj_rough_y:g} m" if has_rough
                                   else f"Not used by the {clust_variant_name} result.")

                    with col_viz3:
                        st.markdown("**External Reference Points**")
                        show_external = st.checkbox("Show external points",
                                                    **widget_default("pdp_show_external", bool(viz_external_points)),
                                                    key="pdp_show_external", disabled=not viz_external_points)
                        st.caption(f"Used: {len(viz_external_points)} external point(s)" if viz_external_points
                                   else "External points were off for these results.")

                    show_buffers = show_buffers and has_buffer
                    show_rough = show_rough and has_rough
                    viz_rough_x, viz_rough_y = traj_rough_x, traj_rough_y

                    if show_buffers or show_rough:
                        st.info(f"""
                        **Visualisation Legend:**
                        - **Buffer points** (small X markers): Actual extra data points added in 'buffer' variant (4 points per original: left, right, up, down)
                        - **Rough zones** (dashed rectangles): Tolerance zones for 'rough' variant - points within this rectangle are considered "approximately equal"
                        
                        **Key Difference:**
                        - Buffer = MORE data points (expands dataset)
                        - Rough = MORE tolerance in comparison (same dataset, different comparison logic)
                        """)
                    
                    st.markdown("---")
                    
                    # Generate visualization
                    if len(selected_configs_viz) > 0:
                        fig_traj = pdp_analysis.plot_trajectory_comparison(
                            df=st.session_state.data,
                            config_ids=config_ids,
                            selected_configs=selected_configs_viz,
                            start_time=start_time,
                            end_time=end_time,
                            selected_objects=selected_objects_viz,
                            cluster_labels=section_cluster_labels,
                            distance_matrix=clust_distance_matrix,
                            max_possible_distance=pdp_max_distance(active_variant_clust),
                            show_buffers=show_buffers,
                            buffer_x=traj_buffer_x,
                            buffer_y=traj_buffer_y,
                            show_rough=show_rough,
                            rough_x=viz_rough_x,
                            rough_y=viz_rough_y,
                            show_court=(st.session_state.court_type == 'Tennis'),
                            external_points=viz_external_points if show_external else None
                        )
                        
                        render_interactive_chart(fig_traj, 
                                               caption=f"Comparing {len(selected_configs_viz)} configurations | " +
                                                      f"Time window: {format_tst(start_time)} - {format_tst(end_time)}")
                        
                        # Show pairwise similarities if 2+ configs selected
                        # Filter to only configs that exist in current config_ids (handles stale session state)
                        valid_configs_viz = [c for c in selected_configs_viz if c in config_ids]
                        if len(valid_configs_viz) >= 2:
                            st.markdown(f"**Pairwise Distances** (variant {clust_variant_name}):")
                            sim_data = pdp_pair_rows(config_ids, clust_distance_matrix,
                                                     pdp_max_distance(active_variant_clust), valid_configs_viz)
                            sim_df = pd.DataFrame(sim_data)
                            st.dataframe(sim_df, use_container_width=True, hide_index=True)
                            st.caption(PDP_COMPLEMENT_NOTE)
                    else:
                        st.warning("Please select at least one configuration to visualise.")
                    
                    # ===============================================================
                    # EXPORT FUNCTIONALITY
                    # ===============================================================
                    st.markdown("---")
                    st.markdown('### Export Results',
                                help='Download PDP analysis results:  \n  \n• Distance matrix (CSV format)  \n• Cluster assignments  \n• Similarity rankings for all configurations')
                    
                    # Variant selector for Export
                    col_exp_var, _ = st.columns([1, 3])
                    with col_exp_var:
                        exp_variant_name = st.selectbox(
                            "Variant to Export",
                            available_options,
                            key="pdp_exp_variant"
                        )
                        active_variant_exp = variant_map_reverse[exp_variant_name]
                    st.caption(pdp_variant_caption(active_variant_exp))

                    # Get data for export
                    exp_distance_matrix = st.session_state.pdp_results_all[active_variant_exp]
                    
                    # Export the user's chosen partition (never the recommendation), computed for the export
                    # variant from its own distance matrix
                    exp_n_clusters = chosen_n_clusters
                    exp_recommended_n = pdp_analysis.detect_optimal_clusters(exp_distance_matrix)
                    exp_cluster_labels = pdp_partition(active_variant_exp, exp_n_clusters)
                    if active_variant_exp == active_variant_clust:
                        st.caption(f"Cluster labels: the partition shown above ({exp_n_clusters} clusters, "
                                   f"variant {exp_variant_name}).")
                    else:
                        st.caption(f"Cluster labels for variant **{exp_variant_name}** with your chosen "
                                   f"{exp_n_clusters} clusters. This differs from the variant shown above "
                                   f"({clust_variant_name}), so memberships can differ.")
                    
                    col_exp1, col_exp2, col_exp3 = st.columns(3)
                    
                    with col_exp1:
                        # Export distance matrix
                        dist_csv, cluster_csv = pdp_analysis.export_pdp_results_to_csv(
                            distance_matrix=exp_distance_matrix,
                            config_ids=config_ids,
                            cluster_labels=exp_cluster_labels
                        )
                        
                        st.download_button(
                            label="Download Distance Matrix",
                            data=dist_csv,
                            file_name=f"pdp_distance_matrix_{active_variant_exp}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            help="Full pairwise PDP distance matrix"
                        )
                    
                    with col_exp2:
                        # Export cluster assignments
                        if cluster_csv is not None:
                            st.download_button(
                                label="Download Cluster Labels",
                                data=cluster_csv,
                                file_name=f"pdp_clusters_{active_variant_exp}_k{exp_n_clusters}.csv",
                                mime="text/csv",
                                use_container_width=True,
                                help=f"Configuration cluster assignments: your chosen {exp_n_clusters} clusters, "
                                     f"variant {exp_variant_name} (recommended count: {exp_recommended_n})"
                            )
                        else:
                            st.button(
                                "No Clusters Yet",
                                disabled=True,
                                use_container_width=True,
                                help="Assign clusters first using the slider above"
                            )
                    
                    with col_exp3:
                        # Export similarity rankings
                        max_k_export = max(1, len(config_ids) - 1)
                        if st.session_state.get('pdp_top_k_export', 1) > max_k_export:
                            st.session_state.pdp_top_k_export = max_k_export   # fewer configurations selected
                        top_k_export = st.number_input(
                            "Top K per configuration (export only)",
                            min_value=1,
                            max_value=max_k_export,
                            **widget_default("pdp_top_k_export", min(10, max_k_export)),
                            key="pdp_top_k_export",
                            help="Exports a ranking for EVERY configuration. Separate from the on-screen "
                                 "'Find Similar Configurations' query, which ranks one target with its own K."
                        )
                        
                        rankings_csv = pdp_analysis.export_similarity_rankings_to_csv(
                            config_ids=config_ids,
                            distance_matrix=exp_distance_matrix,
                            top_k=top_k_export,
                            max_possible_distance=pdp_max_distance(active_variant_exp)
                        )

                        st.download_button(
                            label="Download Rankings",
                            data=rankings_csv,
                            file_name=f"pdp_similarity_rankings_{active_variant_exp}.csv",
                            mime="text/csv",
                            use_container_width=True,
                            help=f"Top {top_k_export} similar configs for each configuration: raw PDP distance, "
                                 f"normalised distance (%) and its complement (100 − %), variant {exp_variant_name}"
                        )
                        if pdp_max_distance(active_variant_exp) is None:
                            st.caption("Percentages omitted: the run context is incomplete. Compute again.")
                # End of Clustering & Projection expander
                
                # ===============================================================
                # SECTION 3: PARAMETER IMPACT ANALYSIS (FEATURE #2)
                # ===============================================================
                with st.expander("Parameter Impact Analysis (Compare PDP Variants)", expanded=False):
                    st.markdown('### Parameter Impact Analysis',
                                help='Compare how buffer and rough parameters affect PDP distances.  \n  \nThis analysis computes distances using all four PDP variants and visualises:  \n• How distances change across variants  \n• Which configuration pairs are most affected by parameters  \n• Correlation between variants  \n  \nUse this to:  \n• Understand parameter sensitivity in your dataset  \n• Choose the best variant for your analysis  \n• Identify configurations that behave differently with parameters  \n  \nComputes PDP distances for ALL four variants:  \n• Fundamental (baseline - no parameters)  \n• Buffer (adds virtual points around each position)  \n• Rough (treats positions within a tolerance as equal)  \n• Buffer + Rough (combined)  \n  \nNote: This may take a moment as it computes 4 distance matrices.')
                    
                    # Parameter configuration for comparison
                    st.markdown("---")
                    st.markdown("#### Set Parameters for Comparison")
                    comp_run = st.session_state.get('pdp_run_settings') or {}
                    st.caption("Trial values for this comparison only: it recalculates all four variants with the "
                               "Buffer and Rough values below, using the data, configurations, objects, time range, "
                               "window and external points of the main completed run. The main results above and "
                               "the Buffer and Rough fields at the top are not changed.")
                    
                    col_comp1, col_comp2 = st.columns(2)
                    
                    with col_comp1:
                        st.markdown("**Buffer Parameters** (Data Expansion)")
                        buffer_x_comp = st.number_input(
                            "Buffer X (meters)",
                            min_value=0.0,
                            max_value=5.0,
                            value=0.5,
                            step=0.1,
                            key="comp_buffer_x",
                            help="Horizontal buffer distance - adds extra points left/right of each position"
                        )
                        buffer_y_comp = st.number_input(
                            "Buffer Y (meters)",
                            min_value=0.0,
                            max_value=5.0,
                            value=0.5,
                            step=0.1,
                            key="comp_buffer_y",
                            help="Vertical buffer distance - adds extra points above/below each position"
                        )
                    
                    with col_comp2:
                        st.markdown("**Rough Parameters** (Comparison Tolerance)")
                        rough_x_comp = st.number_input(
                            "Rough X (meters)",
                            min_value=0.0,
                            max_value=5.0,
                            value=0.3,
                            step=0.1,
                            key="comp_rough_x",
                            help="Horizontal tolerance - points within this distance considered equal in X"
                        )
                        rough_y_comp = st.number_input(
                            "Rough Y (meters)",
                            min_value=0.0,
                            max_value=5.0,
                            value=0.3,
                            step=0.1,
                            key="comp_rough_y",
                            help="Vertical tolerance - points within this distance considered equal in Y"
                        )
                    
                    # Show summary of what will be compared
                    st.markdown("---")
                    st.markdown("### Comparison Summary")
                    
                    comp_summary = f"""
                    | Variant | Buffer X | Buffer Y | Rough X | Rough Y |
                    |---------|----------|----------|---------|---------|
                    | Fundamental | 0.0 m | 0.0 m | 0.0 m | 0.0 m |
                    | Buffer | **{buffer_x_comp:.1f} m** | **{buffer_y_comp:.1f} m** | 0.0 m | 0.0 m |
                    | Rough | 0.0 m | 0.0 m | **{rough_x_comp:.1f} m** | **{rough_y_comp:.1f} m** |
                    | Buffer + Rough | **{buffer_x_comp:.1f} m** | **{buffer_y_comp:.1f} m** | **{rough_x_comp:.1f} m** | **{rough_y_comp:.1f} m** |
                    """
                    st.markdown(comp_summary)
                    
                    # Validation check
                    if buffer_x_comp == 0 and buffer_y_comp == 0 and rough_x_comp == 0 and rough_y_comp == 0:
                        st.warning("All parameters are set to 0. This means all variants will produce identical results. Please set buffer or rough values > 0 to see meaningful differences.")
                    
                    st.markdown("---")
                    
                    # Results belong to the main completed run and these trial values
                    comp_key = (st.session_state.get('pdp_run_signature'),
                                buffer_x_comp, buffer_y_comp, rough_x_comp, rough_y_comp)
                    comp_external = pdp_run_external()
                    if (pdp_reference_ui.xy_view_available("variant comparison (its Buffer/Rough fields are X/Y)") and
                            st.button("Compare All PDP Variants", key="compare_variants", type="primary")):
                        comp_variants = list(PDP_VARIANT_NAMES)
                        n_comp_pairs = len(comp_run['configs']) * (len(comp_run['configs']) - 1) // 2
                        with st.status(f"Comparing all 4 PDP variants: {n_comp_pairs:,} configuration pairs "
                                       "per variant", expanded=True) as comp_status:
                            comp_progress = PdpProgress(comp_variants)
                            try:
                                # Compare all variants with the trial parameters on the main run's inputs
                                variant_results = pdp_analysis.compare_pdp_variants(
                                    df=st.session_state.data,
                                    selected_configs=tuple(comp_run['configs']),
                                    selected_objects=tuple(comp_run['objects']),
                                    start_time=comp_run['start'],
                                    end_time=comp_run['end'],
                                    window_length=comp_run['window'],
                                    buffer_x=buffer_x_comp,
                                    buffer_y=buffer_y_comp,
                                    rough_x=rough_x_comp,
                                    rough_y=rough_y_comp,
                                    progress=comp_progress,
                                    external_points=tuple(comp_external) or None
                                )
                                comp_progress.finish()
                            except Exception:
                                comp_status.update(label="Variant comparison failed", state="error")
                                variant_results = None
                                # Earlier comparison results used other settings: do not show them as this one
                                st.session_state.pop('variant_comparison_results', None)
                                failed_at = (PDP_VARIANT_NAMES.get(comp_progress.current, 'preparation')
                                             if comp_progress.current else 'summary statistics')
                                st.error(f"**Variant comparison failed during the {failed_at} step.** "
                                         "The main PDP results above are not affected.\n\n"
                                         f"**Settings:** {pdp_settings_text(len(comp_run['configs']), comp_run['objects'], comp_run['start'], comp_run['end'], comp_run['window'], comp_variants, (buffer_x_comp, buffer_y_comp), (rough_x_comp, rough_y_comp), len(comp_external))}\n\n"
                                         "Try fewer configurations or a shorter time range, then click "
                                         "**Compare All PDP Variants** again.")
                                with st.expander("Technical details"):
                                    st.code(traceback.format_exc())
                            else:
                                comp_status.update(label="Variant comparison ready", state="complete", expanded=False)

                        if variant_results is not None:
                            st.session_state['variant_comparison_results'] = {'key': comp_key,
                                                                              'results': variant_results}
                            st.rerun()

                    # Show results only for the current main run and the current trial values
                    stored_comparison = st.session_state.get('variant_comparison_results')
                    if stored_comparison and stored_comparison.get('key') != comp_key:
                        st.info("The previous comparison used another main run or other trial values. "
                                "Click **Compare All PDP Variants** to compare with the current values.")
                    elif stored_comparison:
                        variant_results = stored_comparison['results']

                        st.markdown("---")
                        st.markdown("### Comparison Results")
                        st.caption(
                            f"Compared on the main run ({len(comp_run['configs'])} configurations, objects "
                            f"{', '.join(map(str, comp_run['objects']))}, tst {comp_run['start']:g}–{comp_run['end']:g}, "
                            f"window {comp_run['window']}, "
                            + (f"{len(comp_external)} external point(s)" if comp_external else "external points off")
                            + f"): Fundamental (no Buffer, no Rough); Buffer X/Y {buffer_x_comp:g}/{buffer_y_comp:g} m; "
                            f"Rough X/Y {rough_x_comp:g}/{rough_y_comp:g} m; Buffer + Rough with both. "
                            "Distances are raw PDP distances.")
                        
                        # Statistics table
                        st.markdown("#### Distance Statistics by Variant")
                        
                        stats_data = []
                        for variant_name in ['fundamental', 'buffer', 'rough', 'buffer_rough']:
                            data = variant_results[variant_name]
                            stats_data.append({
                                'Variant': {
                                    'fundamental': 'Fundamental',
                                    'buffer': 'Buffer',
                                    'rough': 'Rough',
                                    'buffer_rough': 'Buffer + Rough'
                                }[variant_name],
                                'Mean': f"{data['mean']:.2f}",
                                'Median': f"{data['median']:.2f}",
                                'Std Dev': f"{data['std']:.2f}",
                                'Min': f"{data['min']:.2f}",
                                'Max': f"{data['max']:.2f}"
                            })
                        
                        stats_df = pd.DataFrame(stats_data)
                        st.dataframe(stats_df, use_container_width=True, hide_index=True)
                        
                        # Box plot comparison
                        st.markdown("---")
                        st.markdown("#### Distribution Comparison")
                        st.caption("Box plots show the distribution of pairwise distances for each variant")
                        
                        fig_box = pdp_analysis.create_parameter_comparison_plot(variant_results)
                        render_interactive_chart(fig_box)
                        
                        # Interpretation
                        fund_mean = variant_results['fundamental']['mean']
                        buffer_mean = variant_results['buffer']['mean']
                        rough_mean = variant_results['rough']['mean']
                        br_mean = variant_results['buffer_rough']['mean']
                        
                        col_interp1, col_interp2 = st.columns(2)
                        
                        if fund_mean == 0:
                            st.caption("All Fundamental distances are 0, so changes relative to Fundamental "
                                       "cannot be expressed as percentages.")
                        with col_interp1:
                            buffer_change = ((buffer_mean - fund_mean) / fund_mean * 100) if fund_mean else float('nan')
                            if fund_mean == 0:
                                st.metric("Buffer Impact (mean raw distance)", f"{buffer_mean:.1f}")
                            elif buffer_change > 0:
                                st.metric("Buffer Impact", f"+{buffer_change:.1f}%", 
                                         delta="Increases distances", delta_color="normal")
                            else:
                                st.metric("Buffer Impact", f"{buffer_change:.1f}%",
                                         delta="Decreases distances", delta_color="inverse")
                        
                        with col_interp2:
                            rough_change = ((rough_mean - fund_mean) / fund_mean * 100) if fund_mean else float('nan')
                            if fund_mean == 0:
                                st.metric("Rough Impact (mean raw distance)", f"{rough_mean:.1f}")
                            elif rough_change > 0:
                                st.metric("Rough Impact", f"+{rough_change:.1f}%",
                                         delta="Increases distances", delta_color="normal")
                            else:
                                st.metric("Rough Impact", f"{rough_change:.1f}%",
                                         delta="Decreases distances", delta_color="inverse")
                        
                        # Scatter plots
                        st.markdown("---")
                        st.markdown("#### Pairwise Distance Comparison")
                        st.caption("Each point is a configuration pair. Points above diagonal: parameter increases distance; below: decreases distance")
                        
                        fig_scatter = pdp_analysis.create_parameter_sensitivity_scatter(variant_results)
                        render_interactive_chart(fig_scatter)
                        
                        # Correlation heatmap
                        st.markdown("---")
                        st.markdown("#### Variant Correlation")
                        st.caption("How strongly do variants agree on distance rankings?")
                        
                        fig_corr = pdp_analysis.create_correlation_heatmap(variant_results)
                        render_interactive_chart(fig_corr)
                        
                        # Interpretation guide
                        with st.expander("How to Interpret These Results"):
                            st.markdown("""
                            **Statistics Table:**
                            - **Mean/Median**: Average distance between configurations
                            - Higher values → configurations are more different on average
                            - Compare across variants to see parameter impact
                            
                            **Box Plot:**
                            - **Box**: Middle 50% of distances (25th to 75th percentile)
                            - **Line in box**: Median distance
                            - **Diamond**: Mean distance
                            - **Whiskers**: Range of typical distances
                            - **Outliers**: Unusual configuration pairs
                            
                            **Scatter Plots:**
                            - **Points above diagonal**: Parameter makes distances LARGER
                            - **Points below diagonal**: Parameter makes distances SMALLER
                            - **Points on diagonal**: Parameter has no effect on that pair
                            - Look for systematic patterns or outlier points
                            
                            **Correlation Heatmap:**
                            - **High correlation (red, ~1.0)**: Variants rank configuration pairs similarly
                            - **Low correlation (blue, ~0)**: Variants disagree on rankings
                            - Fundamental vs Buffer+Rough: How much do ALL parameters change results?
                            
                            **What to look for:**
                            1. **Large differences in mean**: Parameters significantly affect your data
                            2. **Points far from diagonal**: Some pairs very sensitive to parameters
                            3. **Low correlations**: Different variants capture different aspects
                            4. **High correlations**: Variants largely agree, choose simplest (fundamental)
                            """)
                # End of Parameter Impact Analysis expander
                
                # =================================================================
                # SECTION 4: CONFIGURATION SIMILARITY EXPLORER (FEATURE #5)
                # =================================================================
                with st.expander("Configuration Similarity Explorer (Find Similar/Dissimilar Configs)", expanded=False):
                    st.markdown('### Configuration Similarity Explorer',
                                help="Explore neighborhoods and find similar/dissimilar configurations.  \n  \nThis tool helps you understand the similarity landscape of your configurations:  \n  \nUse Cases:  \n• Find similar configs: Identify configurations with comparable trajectory behaviour  \n• Find dissimilar configs: Discover configurations that produce very different results  \n• Explore neighborhoods: Visualise which configurations cluster together  \n• Validate parameter choices: See if parameter changes create meaningful distinctions  \n  \nHow it works:  \n1. Select a target configuration to analyse  \n2. The tool finds its k nearest and k farthest neighbors in distance space  \n3. Visualisations show the configuration's position relative to others  \n  \nWhen to use:  \n• After computing PDP distances to explore the configuration space  \n• To understand if certain parameters create distinct behaviour patterns  \n• To select representative configurations for further analysis")
                
                    # Check if distance matrix is available
                    if 'pdp_distance_matrix' in st.session_state and st.session_state.pdp_distance_matrix is not None:
                        config_ids = list(st.session_state.get('pdp_config_ids', []))

                        if len(config_ids) < 2:
                            st.warning("Need at least 2 configurations for similarity analysis.")
                        else:
                            sim_variant_name = st.selectbox("Variant for the Similarity Explorer", available_options,
                                                            key="pdp_sim_variant")
                            sim_variant = variant_map_reverse[sim_variant_name]
                            st.caption(pdp_variant_caption(sim_variant) + ". Separate from the main "
                                       "'Find Similar Configurations' query and K.")
                            distance_matrix = st.session_state.pdp_results_all[sim_variant]
                            sim_max_possible = pdp_max_distance(sim_variant)

                            # Keep the stored query and K valid for the current configurations
                            sim_max_k = min(20, len(config_ids) - 1)
                            # (Streamlit may already have reset the widget, so the last target is kept separately)
                            last_target = st.session_state.get('_similarity_last_target')
                            if last_target is not None and last_target not in config_ids:
                                st.info(f"Similarity Explorer target reset to {config_ids[0]}: {last_target} "
                                        "is not in the current results.")
                            if st.session_state.get('similarity_target_config') not in config_ids:
                                st.session_state.similarity_target_config = config_ids[0]
                            if st.session_state.get('similarity_k', 1) > sim_max_k:
                                st.session_state.similarity_k = sim_max_k

                            # Configuration selection
                            st.markdown("### Select Target Configuration")

                            col_target, col_k = st.columns([3, 1])

                            with col_target:
                                target_config = st.selectbox(
                                    "Target Configuration",
                                    options=config_ids,
                                    key="similarity_target_config",
                                    help="Configuration to analyse"
                                )
                                st.session_state._similarity_last_target = target_config

                            with col_k:
                                k_neighbors = st.number_input(
                                    "Number of Neighbors",
                                    min_value=1,
                                    max_value=sim_max_k,
                                    **widget_default("similarity_k", min(5, sim_max_k)),
                                    key="similarity_k",
                                    help="How many similar/dissimilar configs to show (the target itself is excluded)"
                                )
                            
                            if target_config:
                                # Find similar and dissimilar configurations
                                similarity_results = pdp_analysis.find_similar_and_dissimilar_configs(
                                    distance_matrix=distance_matrix,
                                    config_ids=config_ids,
                                    target_config=target_config,
                                    k=k_neighbors
                                )
                                
                                # Display results in two columns
                                st.markdown("### Similar & Dissimilar Configurations")
                                
                                col_sim, col_dissim = st.columns(2)
                                
                                with col_sim:
                                    st.markdown("#### Most Similar")
                                    st.caption(f"Top {k_neighbors} configurations closest to {target_config}")
                                    
                                    similar_data = []
                                    for rank, (config, dist) in enumerate(similarity_results['similar'], 1):
                                        normalised = pdp_analysis.normalised_pdp_percent(dist, sim_max_possible)
                                        similar_data.append({
                                            'Rank': f"#{rank}",
                                            'Config': config,
                                            'Raw PDP distance': f"{dist:g}",
                                            'Normalised distance (%)': f"{normalised:.2f}%" if normalised is not None else "n/a"
                                        })
                                    
                                    if similar_data:
                                        similar_df = pd.DataFrame(similar_data)
                                        st.dataframe(similar_df, use_container_width=True, hide_index=True)
                                    else:
                                        st.info("No similar configurations found")
                                
                                with col_dissim:
                                    st.markdown("#### Most Dissimilar")
                                    st.caption(f"Top {k_neighbors} configurations farthest from {target_config}")
                                    
                                    dissimilar_data = []
                                    for rank, (config, dist) in enumerate(similarity_results['dissimilar'], 1):
                                        normalised = pdp_analysis.normalised_pdp_percent(dist, sim_max_possible)
                                        dissimilar_data.append({
                                            'Rank': f"#{rank}",
                                            'Config': config,
                                            'Raw PDP distance': f"{dist:g}",
                                            'Normalised distance (%)': f"{normalised:.2f}%" if normalised is not None else "n/a"
                                        })
                                    
                                    if dissimilar_data:
                                        dissimilar_df = pd.DataFrame(dissimilar_data)
                                        st.dataframe(dissimilar_df, use_container_width=True, hide_index=True)
                                    else:
                                        st.info("No dissimilar configurations found")
                                
                                # Neighborhood visualization
                                st.markdown("---")
                                st.markdown('### Neighborhood Graph',
                                            help='How to read this:  \n  \n• Red star: Your selected target configuration  \n• Orange circles: Nearest neighbors  \n• Orange lines: Connections to neighbors  \n• Grey/coloured dots: All other configurations  \n• Closer in 2D space → More similar trajectories')
                                st.caption(f"MDS projection showing {target_config}'s neighborhood. Lines connect to {k_neighbors} nearest neighbors.")
                                
                                # Colours: the user's chosen partition of this variant (not the trajectory
                                # Clustering method's labels)
                                st.caption(f"Colours show your chosen {chosen_n_clusters} clusters for the "
                                           f"{sim_variant_name} result.")
                                with pdp_view_guard("neighbourhood graph", "Choose another target or variant to retry."):
                                    fig_neighborhood = pdp_analysis.create_neighborhood_visualization(
                                        distance_matrix=distance_matrix,
                                        config_ids=config_ids,
                                        target_config=target_config,
                                        cluster_labels=pdp_partition(sim_variant, chosen_n_clusters),
                                        k=k_neighbors
                                    )
                                    render_interactive_chart(fig_neighborhood)
                                
                                # Interpretation guide
                                with st.expander("Interpretation Guide"):
                                    st.markdown(f"""
                                    **Understanding {target_config}'s Position:**
                                    
                                    1. **Similar Configurations (small distances):**
                                       - These configs produce trajectory patterns very close to {target_config}
                                       - Parameters likely have similar effects on trajectory behaviour
                                       - Could be grouped together for analysis
                                       - Consider if parameters differ: meaningful or redundant?
                                    
                                    2. **Dissimilar Configurations (large distances):**
                                       - These configs produce very different trajectory patterns
                                       - Parameters create distinct behaviour
                                       - Useful for understanding parameter impact boundaries
                                       - May represent different "regimes" of trajectory behaviour
                                    
                                    3. **Neighborhood Graph:**
                                       - **Dense clusters**: Groups of similar configurations
                                       - **Isolated points**: Unique or extreme parameter combinations
                                       - **Bridge positions**: Configs connecting different clusters
                                       - If clusters align with parameter ranges → parameters matter
                                    
                                    4. **What to look for:**
                                       - **Tight neighborhood**: {target_config} in dense cluster → robust pattern
                                       - **Isolated position**: {target_config} is unique → extreme parameters?
                                       - **Gradual distances**: Smooth transitions between configs
                                       - **Distance jumps**: Sudden changes suggest parameter thresholds
                                    
                                    5. **Next steps:**
                                       - Compare parameter values of similar configs
                                       - Investigate what makes dissimilar configs different
                                       - Use this to select representative configurations
                                       - Validate that distance metric captures meaningful differences
                                    """)
                        # End of Configuration Similarity Explorer expander
                    
                    else:
                        st.info("Compute a distance matrix first (above) to use the Similarity Explorer.")
                
                # =================================================================
                # SECTION 5: CLUSTER QUALITY METRICS (FEATURE #8)
                # =================================================================
                with st.expander("Cluster Quality Metrics (Evaluate Clustering Quality)", expanded=False):
                    st.markdown('### Cluster Quality Metrics',
                                help='Evaluate clustering quality and find optimal number of clusters.  \n  \n• Silhouette Score (-1 to 1, higher is better): Measures cluster cohesion vs separation. >0.7=strong, 0.5-0.7=reasonable, <0.5=weak structure.  \n• Davies-Bouldin Index (≥0, lower is better): Ratio of within-cluster to between-cluster distances.  \n• Calinski-Harabasz Score (≥0, higher is better): Ratio of between-cluster to within-cluster dispersion.  \n• Elbow Method (Inertia): Within-cluster sum of squares - look for elbow point.  \n  \nUse cases: Determine optimal k, validate results, compare approaches, identify natural clusters.  \n  \nTests clustering quality for k=2 to k=max_k and identifies optimal k for each metric.')
                    
                    # Check if distance matrix and clustering are available
                    if 'pdp_distance_matrix' in st.session_state and st.session_state.pdp_distance_matrix is not None:
                        config_ids = list(st.session_state.get('pdp_config_ids', []))

                        n_configs = len(config_ids)

                        if n_configs < 3:
                            st.warning(f"Cluster quality needs at least 3 configurations (the current results have "
                                       f"{n_configs}): every k from 2 to the number of configurations minus 1 is "
                                       "tested. Select more configurations in the sidebar and compute again.")
                        else:
                            quality_variant_name = st.selectbox("Variant for Cluster Quality", available_options,
                                                                key="pdp_quality_variant")
                            quality_variant = variant_map_reverse[quality_variant_name]
                            st.caption(pdp_variant_caption(quality_variant) + ". Exploratory: evaluating k values "
                                       "does not change your chosen number of clusters.")
                            distance_matrix = st.session_state.pdp_results_all[quality_variant]

                            st.markdown("### Configuration")

                            col_minK, col_maxK, col_compute = st.columns([1, 1, 2])

                            # Calculate valid range for k (keep stored values valid for these results)
                            max_possible_k = min(10, n_configs - 1)
                            for k_key, k_default in (('cluster_quality_min_k', 2), ('cluster_quality_max_k', max_possible_k)):
                                if k_key in st.session_state and not 2 <= st.session_state[k_key] <= max_possible_k:
                                    st.session_state[k_key] = min(max(st.session_state[k_key], 2), max_possible_k)
                            if st.session_state.get('cluster_quality_max_k', max_possible_k) < st.session_state.get('cluster_quality_min_k', 2):
                                st.session_state.cluster_quality_max_k = st.session_state.cluster_quality_min_k

                            with col_minK:
                                min_k = st.number_input(
                                    "Min k (clusters)",
                                    min_value=2,
                                    max_value=max_possible_k,
                                    **widget_default("cluster_quality_min_k", 2),
                                    key="cluster_quality_min_k",
                                    help="Minimum number of clusters to test"
                                )

                            with col_maxK:
                                max_k = st.number_input(
                                    "Max k (clusters)",
                                    min_value=min_k,
                                    max_value=max_possible_k,
                                    **widget_default("cluster_quality_max_k", min(5, max_possible_k)),
                                    key="cluster_quality_max_k",
                                    help="Maximum number of clusters to test"
                                )

                            # Results belong to this run, variant and k range
                            quality_key = (st.session_state.get('pdp_run_signature'), quality_variant, min_k, max_k)
                            with col_compute:
                                st.write("")  # Spacing
                                st.write("")
                                if st.button("Evaluate Cluster Quality", type="primary", key="compute_cluster_quality"):
                                    # Earlier metrics may use another k range: never show them as this request's
                                    st.session_state.pop('cluster_quality_metrics', None)
                                    metrics_results = None
                                    with pdp_view_guard(f"cluster quality metrics for k={min_k} to k={max_k}",
                                                        "Try a smaller k range, then click Evaluate Cluster Quality again."):
                                        with st.spinner(f"Computing quality metrics for k={min_k} to k={max_k}..."):
                                            metrics_results = pdp_analysis.compute_cluster_quality_metrics(
                                                distance_matrix=distance_matrix,
                                                min_k=min_k,
                                                max_k=max_k
                                            )
                                    if metrics_results is not None:
                                        st.session_state['cluster_quality_metrics'] = {'key': quality_key,
                                                                                       'results': metrics_results}
                                        st.rerun()

                            # Show results only for the current run, variant and k range
                            stored_quality = st.session_state.get('cluster_quality_metrics')
                            if stored_quality and stored_quality.get('key') != quality_key:
                                st.info("The previous evaluation used another run, variant or k range. Click "
                                        "**Evaluate Cluster Quality** to evaluate the current choice.")
                            elif stored_quality:
                                metrics_results = stored_quality['results']

                                st.markdown("---")
                                st.markdown("### Quality Metrics Comparison")
                                st.caption(f"{quality_variant_name} result, k = {min_k} to {max_k}. Silhouette and "
                                           "inertia use the PDP distances directly. Davies–Bouldin and "
                                           "Calinski–Harabasz need coordinates, so they are calculated on a 2D MDS "
                                           "embedding of the PDP distances: approximate, not direct metrics of the "
                                           "PDP distance space.")
                                
                                # Create and show the multi-panel plot
                                fig_metrics = pdp_analysis.create_quality_metrics_plot(metrics_results)
                                render_interactive_chart(fig_metrics)

                                metrics_df = pd.DataFrame({
                                    'k': metrics_results['k_values'],
                                    'Silhouette_Score': metrics_results['silhouette'],
                                    'Davies_Bouldin_Index_2D_MDS': metrics_results['davies_bouldin'],
                                    'Calinski_Harabasz_Score_2D_MDS': metrics_results['calinski_harabasz'],
                                    'Inertia': metrics_results['inertia'],
                                })
                                st.download_button(
                                    label="Download Metrics as CSV",
                                    data=metrics_df.to_csv(index=False),
                                    file_name=f"pdp_cluster_quality_{quality_variant}_k{min_k}-{max_k}.csv",
                                    mime="text/csv",
                                    key="download_cluster_quality",
                                    help=f"Exact scores for each k shown in the chart above, variant {quality_variant_name}"
                                )

                                st.markdown("""
                                **How to read this:**
                                - **Red stars**: Optimal k for each metric
                                - Look for **agreement** across metrics
                                - **Silhouette & CH**: Higher peaks = better clustering
                                - **Davies-Bouldin**: Lower valleys = better clustering
                                - **Inertia**: Look for "elbow" where curve flattens
                                """)
                                
                                # Get optimal k consensus
                                st.markdown("---")
                                st.markdown("### Optimal Cluster Recommendations")
                                
                                consensus = pdp_analysis.get_optimal_k_consensus(metrics_results)
                                
                                col_consensus, col_details = st.columns([1, 2])
                                
                                with col_consensus:
                                    st.metric(
                                        "Consensus Recommendation",
                                        f"k = {consensus['consensus_k']}",
                                        delta=consensus['consensus_strength'],
                                        help="Most commonly recommended k across all metrics"
                                    )
                                
                                with col_details:
                                    st.markdown("#### Optimal k by Metric")
                                    optimal_k_data = []
                                    for metric_name, k_val in consensus['optimal_k_per_metric'].items():
                                        optimal_k_data.append({
                                            'Metric': {
                                                'silhouette': 'Silhouette Score',
                                                'davies_bouldin': 'Davies-Bouldin Index (on 2D MDS)',
                                                'calinski_harabasz': 'Calinski-Harabasz Score (on 2D MDS)',
                                                'elbow': 'Elbow Method'
                                            }[metric_name],
                                            'Optimal k': k_val,
                                            'Match': '✓' if k_val == consensus['consensus_k'] else ''
                                        })
                                    
                                    optimal_df = pd.DataFrame(optimal_k_data)
                                    st.dataframe(optimal_df, use_container_width=True, hide_index=True)
                                
                                # Detailed silhouette analysis for the chosen partition of the selected variant
                                if quality_variant in st.session_state.pdp_results_all:
                                    st.markdown("---")
                                    st.markdown("### Detailed Silhouette Analysis")
                                    st.caption(f"Per-configuration silhouette scores for the chosen partition "
                                               f"({chosen_n_clusters} clusters, variant {quality_variant})")

                                    # Labels and distances of the same variant and run
                                    distance_matrix = st.session_state.pdp_results_all[quality_variant]
                                    cluster_labels = pdp_partition(quality_variant, chosen_n_clusters)
                                    
                                    fig_silhouette = pdp_analysis.create_silhouette_per_cluster_plot(
                                        distance_matrix=distance_matrix,
                                        cluster_labels=cluster_labels,
                                        config_ids=config_ids
                                    )
                                    render_interactive_chart(fig_silhouette)
                                    
                                    st.markdown("""
                                    **Interpretation:**
                                    - **Each bar**: One configuration's silhouette score
                                    - **Grouped by cluster**: Colours show different clusters
                                    - **Red dashed line**: Average silhouette across all configs
                                    - **Wide bars above average**: Well-clustered configurations
                                    - **Bars below zero**: Configs may be in wrong cluster
                                    - **Uneven cluster sizes**: Some clusters may dominate
                                    """)
                                
                                # Interpretation guide
                                with st.expander("Understanding the Metrics"):
                                    st.markdown(f"""
                                    **Metric Interpretations:**
                                    
                                    1. **Silhouette Score:**
                                       - Range: -1 (wrong cluster) to +1 (perfect cluster)
                                       - > 0.7: Strong, well-separated clusters
                                       - 0.5-0.7: Reasonable structure
                                       - 0.25-0.5: Weak structure, clusters overlap
                                       - < 0.25: No substantial structure
                                    
                                    2. **Davies-Bouldin Index** (calculated on a 2D MDS embedding):
                                       - Lower is better (minimum = 0)
                                       - Measures cluster separation
                                       - < 1.0: Good separation
                                       - 1.0-2.0: Moderate separation
                                       - > 2.0: Poor separation
                                    
                                    3. **Calinski-Harabasz Score** (calculated on a 2D MDS embedding):
                                       - Higher is better
                                       - Ratio of between/within cluster dispersion
                                       - No absolute threshold, compare across k values
                                       - Sharp peak suggests natural cluster count
                                    
                                    4. **Elbow Method (Inertia):**
                                       - Always decreases as k increases
                                       - Look for "elbow" point where improvement slows
                                       - Point of diminishing returns
                                       - Subjective interpretation
                                    
                                    **When Metrics Disagree:**
                                    - Common in real data (no perfect clusters)
                                    - Consider consensus recommendation
                                    - Test multiple k values in your analysis
                                    - Think about domain knowledge: does k make sense?
                                    - Look at dendrogram and MDS for visual validation
                                    
                                    **Red Flags:**
                                    - All metrics suggest k=2: May indicate one outlier cluster
                                    - Metrics wildly disagree: Weak cluster structure
                                    - Silhouette < 0.25 for all k: Configurations may not cluster naturally
                                    - Monotonic trends (no peaks/elbows): Consider other analysis methods
                                    
                                    **Next Steps:**
                                    1. Use recommended k in clustering analysis
                                    2. Examine dendrogram with this k in mind
                                    3. Check MDS projection for visual cluster separation
                                    4. Investigate configurations with low silhouette scores
                                    5. Consider if parameter choices drive clustering
                                    """)
                        # End of Cluster Quality Metrics expander
                    
                    else:
                        st.info("Compute a distance matrix first (above) to use Cluster Quality Metrics.")

                # ========================================
                # SECTION 6: REFERENCE SYSTEMS (G2, R2, R4, C4)
                # ========================================
                pdp_reference_ui.render_reference_explorer(df, pdp_reference)
            else:
                st.caption(PDP_ADVANCED_SECTIONS_NOTE)

    elif analysis_method == "Outlier Detection":
        # Call the modular outlier detection function
        outlier_detection.render_outlier_detection_section(
            data=st.session_state.data,
            selected_configs=st.session_state.shared_selected_configs,
            selected_objects=st.session_state.shared_selected_objects
        )
    
    elif analysis_method == "Heat Maps":
        st.header("Heat Maps")
        try:
            heatmap_df = None
            if uploaded_files:
                first_file = uploaded_files[0]
                first_file.seek(0)
                heatmap_df = pd.read_csv(first_file)
            if heatmap_df is not None:
                fig = create_heatmap(heatmap_df)
                if fig:
                    render_interactive_chart(fig)
            else:
                st.info("Upload at least one CSV file containing sender and receiver identifiers to generate a heat map.")
        except Exception as e:
            st.error(f"Error creating heatmap: {str(e)}")
    
    elif analysis_method == "Clustering":
        st.header("Hierarchical Clustering Methods", help=clustering.HELP['hierarchical'])

        st.info(
            "You choose how the dissimilarity between trajectories is calculated; the application then uses a "
            "compatible linkage rule to merge groups:\n"
            f"- **{clustering.method_label('Features (Euclidean)')}**, Ward linkage\n"
            f"- **{clustering.method_label('Spatial (Chamfer)')}**, average linkage\n"
            f"- **{clustering.method_label('Spatiotemporal (DTW)')}**, average linkage\n\n"
            "Ward needs Euclidean distances, which only the feature-based approach provides. Switching between "
            "approaches therefore changes two analytical choices at once: the dissimilarity and the linkage. "
            "Differences between their results cannot be attributed to the dissimilarity alone.")
        help_cols = st.columns(3)
        help_cols[0].markdown("**Linkage**", help=clustering.HELP['linkage'])
        help_cols[1].markdown("**Ward linkage**", help=clustering.HELP['ward'])
        help_cols[2].markdown("**Average linkage**", help=clustering.HELP['average'])

        # Initialize clustering session state
        clustering.initialize_clustering_session_state()

        # Method selection (stable internal identifiers, canonical labels for display)
        clustering_method = st.radio(
            "Select how trajectory dissimilarity is calculated:",
            clustering.METHOD_IDS,
            format_func=clustering.method_label,
            key="clustering_method_radio",
            horizontal=True,
            help="\n\n".join(f"**{clustering.method_label(m)}**: {clustering.HELP[m]}" for m in clustering.METHOD_IDS)
        )
        st.caption(f"Effective method: **{clustering.method_label(clustering_method, with_linkage=True)}**")

        st.markdown('---')
        
        # Use selections from sidebar
        selected_configs = st.session_state.shared_selected_configs
        selected_objects = st.session_state.shared_selected_objects

        # Time range
        min_time = float(df['tst'].min())
        max_time = float(df['tst'].max())

        init_time_range("clustering_start", "clustering_end", min_time, max_time)
        col1, col2 = st.columns(2)
        with col1:
            start_time = st.number_input(
                "Start time",
                min_value=min_time,
                max_value=max_time,
                step=0.01,
                format="%.2f",
                key="clustering_start"
            )
        with col2:
            end_time = st.number_input(
                "End time",
                min_value=min_time,
                max_value=max_time,
                step=0.01,
                format="%.2f",
                key="clustering_end"
            )
        if not time_range_valid(start_time, end_time):
            st.stop()
        
        # Check if method changed - reset state if so
        if st.session_state.clustering_method != clustering_method:
            st.session_state.clustering_method = clustering_method
            st.session_state.distance_matrix = None
            st.session_state.trajectory_ids = None
            st.session_state.linkage_matrix = None
            st.session_state.optimal_n_clusters = None
            st.session_state.current_n_clusters = None
            st.session_state.cluster_labels = None
            st.session_state.features_df = None
            st.session_state.trajectories = None
            st.session_state.pop('clustering_run', None)
            st.session_state.pop('fig_3d_cluster', None)

        # Inputs of the next computation; results are shown only when they match the computed run
        clustering_fingerprint = clustering.data_fingerprint(df)
        clustering_signature = clustering.run_signature(
            clustering_fingerprint, clustering_method, selected_configs, selected_objects, start_time, end_time)
        
        st.markdown('---')
        
        # Method-specific UI
        if clustering_method == "Features (Euclidean)":
            st.subheader(clustering.method_label('Features (Euclidean)', with_linkage=True),
                         help=clustering.HELP['Features (Euclidean)'] + "\n\n" + clustering.HELP['ward'])
            st.info("Each trajectory is summarised by the selected features. The features are standardised "
                    "(z-scores), Euclidean distances between these vectors are calculated, and Ward linkage builds "
                    "the hierarchy.")

            # Feature selection
            st.markdown("#### Select Features to Use")
            all_features = clustering.ALL_FEATURES
            feature_labels = clustering.FEATURE_SELECTOR_LABELS

            # Initialize default selection in session state if not exists
            if 'feature_selection_default' not in st.session_state:
                st.session_state.feature_selection_default = list(clustering.DEFAULT_FEATURES)
            
            selected_features = st.multiselect(
                "Choose which features to include in the distance calculation:",
                options=all_features,
                default=st.session_state.feature_selection_default,
                format_func=lambda x: feature_labels[x],
                key="selected_features",
                help=("Minimum Speed is the lowest valid segment speed in the interval: distance between consecutive "
                      "positions divided by their elapsed tst. Segments with zero elapsed time (duplicate "
                      "timestamps) or missing values are excluded; genuine standstills count as speed 0. Speeds "
                      "are in coordinate units per tst unit (m/s when coordinates are metres and tst is seconds).")
            )
            
            clustering_signature = clustering.run_signature(
                clustering_fingerprint, clustering_method, selected_configs, selected_objects, start_time, end_time,
                selected_features)
            if not selected_features:
                st.warning("Please select at least one feature to proceed.")
            else:
                st.success(f"{len(selected_features)} feature(s) selected")
            
            # Compute distance matrix button
            if st.button("Compute Feature Distance Matrix", key="compute_features", disabled=not selected_features):
                with st.spinner(f"Extracting {len(selected_features)} feature(s) and computing distances..."):
                    try:
                        distance_matrix, trajectory_ids, features_df, trajectories = clustering.compute_feature_distance_matrix(
                            df, selected_configs, selected_objects, start_time, end_time, selected_features
                        )
                        
                        if distance_matrix is None or len(trajectory_ids) == 0:
                            clear_clustering_results()
                            st.error("No valid trajectories found with the current filters.")
                        else:
                            store_clustering_run(df, clustering_signature, clustering_method, selected_configs,
                                                 selected_objects, start_time, end_time, selected_features,
                                                 distance_matrix, trajectory_ids, trajectories, features_df)
                            st.success(f"Computed distance matrix for {len(trajectory_ids)} trajectories using {len(selected_features)} features!")
                    except Exception as e:
                        clear_clustering_results()
                        st.error(f"Error computing distances: {str(e)}")
            
            # Show features if computed (only for the current inputs)
            clustering_run = st.session_state.get('clustering_run')
            if (st.session_state.get('features_df') is not None and clustering_run
                    and clustering_run['signature'] == clustering_signature):
                with st.expander("Extracted Features"):
                    features_now = st.session_state.features_df
                    formatted_df = clustering.format_features_dataframe(features_now)
                    st.dataframe(formatted_df, column_config=clustering.feature_column_config(features_now))
                    st.caption("Display rounded (sinuosity to six decimals); the values and the download keep full "
                               "precision. Start/End are tst values of the dataset. Durations are in tst units and "
                               "speeds in coordinate units per tst unit; for this 1 Hz data with metric coordinates "
                               "that equals m/s only if one tst step is one second.")
                    st.download_button(
                        "Download Feature Values (CSV, full precision)",
                        clustering.features_csv(features_now),
                        file_name=f"feature_values_features-{'+'.join(clustering_run['features'])}"
                                  f"_run{clustering_run['run_id']}.csv",
                        mime="text/csv", key="download_feature_values")
        
        elif clustering_method == "Spatial (Chamfer)":
            st.subheader(clustering.method_label('Spatial (Chamfer)', with_linkage=True),
                         help=clustering.HELP['Spatial (Chamfer)'] + "\n\n" + clustering.HELP['average'])
            st.info("Trajectories are compared by the locations they occupy (symmetric Chamfer dissimilarity, "
                    "x and y only); average linkage builds the hierarchy from these dissimilarities.")
            
            # Compute distance matrix button
            if st.button("Compute Chamfer Distance Matrix", key="compute_chamfer"):
                with st.spinner("Computing Chamfer distances..."):
                    try:
                        distance_matrix, trajectory_ids, trajectories = clustering.compute_chamfer_distance_matrix(
                            df, selected_configs, selected_objects, start_time, end_time
                        )
                        
                        if distance_matrix is None or len(trajectory_ids) == 0:
                            clear_clustering_results()
                            st.error("No valid trajectories found with the current filters.")
                        else:
                            store_clustering_run(df, clustering_signature, clustering_method, selected_configs,
                                                 selected_objects, start_time, end_time, None,
                                                 distance_matrix, trajectory_ids, trajectories)
                            st.success(f"Computed distance matrix for {len(trajectory_ids)} trajectories!")
                    except Exception as e:
                        clear_clustering_results()
                        st.error(f"Error computing distances: {str(e)}")
        
        elif clustering_method == "Spatiotemporal (DTW)":
            st.subheader(clustering.method_label('Spatiotemporal (DTW)', with_linkage=True),
                         help=clustering.HELP['Spatiotemporal (DTW)'] + "\n\n" + clustering.HELP['average'])
            st.info("Ordered trajectories are aligned with Dynamic Time Warping on (x, y, tst), with tst used "
                    "unscaled as a third coordinate; average linkage builds the hierarchy from these dissimilarities.")
            
            # Compute distance matrix button
            if st.button("Compute DTW Distance Matrix", key="compute_dtw"):
                with st.spinner("Computing DTW distances... This may take a while for many trajectories."):
                    try:
                        distance_matrix, trajectory_ids, trajectories = clustering.compute_dtw_distance_matrix(
                            df, selected_configs, selected_objects, start_time, end_time
                        )
                        
                        if distance_matrix is None or len(trajectory_ids) == 0:
                            clear_clustering_results()
                            st.error("No valid trajectories found with the current filters.")
                        else:
                            store_clustering_run(df, clustering_signature, clustering_method, selected_configs,
                                                 selected_objects, start_time, end_time, None,
                                                 distance_matrix, trajectory_ids, trajectories)
                            st.success(f"Computed distance matrix for {len(trajectory_ids)} trajectories!")
                    except Exception as e:
                        clear_clustering_results()
                        st.error(f"Error computing distances: {str(e)}")
        
        # Results only for the inputs they were computed from (never outdated matrices, clusters or downloads)
        clustering_run = st.session_state.get('clustering_run')
        clustering_current = (clustering_run is not None and st.session_state.get('distance_matrix') is not None
                              and clustering_run['signature'] == clustering_signature)
        if clustering_run is not None and not clustering_current:
            sig_old, sig_new = clustering_run['signature'], clustering_signature
            changed = [name for name, i in (('dataset content', 0), ('method', 1), ('features', 2),
                                            ('configurations', 3), ('objects', 4), ('start', 5), ('end', 6),
                                            ('linkage', 8))
                       if i >= len(sig_old) or sig_old[i] != sig_new[i]]
            st.warning("**Inputs changed. Recompute to update results.** Changed since the last computation: "
                       + ", ".join(changed) + ". Matrices, dendrogram, memberships and downloads of the earlier "
                       "computation are hidden until you compute again.")
        if clustering_current:
            st.caption(f"**Computed run {clustering_run['run_id']}** ({clustering_run['computed_at']}): "
                       f"{clustering.method_label(clustering_run['method'], with_linkage=True)}"
                       + (f" · features {', '.join(clustering_run['features'])}"
                          if clustering_run['method'] == 'Features (Euclidean)' else "")
                       + f" · {len(clustering_run['configs'])} configurations · objects "
                       f"{', '.join(map(str, clustering_run['objects']))} · tst {clustering_run['start']:g}–"
                       f"{clustering_run['end']:g} · {len(clustering_run['trajectory_ids'])} trajectories")
            run_uninformative = clustering_run['variation']['uninformative']
            if run_uninformative:
                st.warning(clustering.uninformative_message(clustering_run))
            elif clustering.constant_feature_note(clustering_run):
                st.info(clustering.constant_feature_note(clustering_run))
            st.markdown('---')
            st.subheader("Distance Matrix Heatmap")

            distance_matrix = st.session_state.distance_matrix
            trajectory_ids = st.session_state.trajectory_ids

            fig_heatmap = go.Figure(data=go.Heatmap(
                z=distance_matrix,
                x=trajectory_ids,
                y=trajectory_ids,
                colorscale='Viridis',
                colorbar=dict(title="Distance"),
                hovertemplate='From: %{y}<br>To: %{x}<br>Distance: %{z:.2f}<extra></extra>'
            ))
            
            fig_heatmap.update_layout(
                title="Pairwise Distance Matrix",
                xaxis_title="Trajectory",
                yaxis_title="Trajectory",
                height=min(600, max(400, len(trajectory_ids) * 20)),
                width=min(800, max(500, len(trajectory_ids) * 20))
            )
            if run_uninformative:
                fig_heatmap.update_traces(zmin=0, zmax=1)   # show zeros as zeros, not as the middle of a ±0.5 scale
            clustering.add_run_header(fig_heatmap, clustering_run, "Pairwise distance matrix")

            st.plotly_chart(fig_heatmap, use_container_width=True)
            if run_uninformative:
                st.caption("Every entry of this matrix is zero: the selected representation gives every pair "
                           "of trajectories the same (zero) dissimilarity.")

            st.markdown('---')
            
            # ========================================
            # STEP 4: Dendrogram & Cluster Assignment
            # ========================================
            run_linkage_label = clustering.LINKAGE_LABELS[clustering_run['linkage']]
            st.subheader(f"Hierarchical Clustering ({run_linkage_label}): Dendrogram and Cluster Assignment",
                         help=clustering.HELP['hierarchical'] + "\n\n" + clustering.HELP[clustering_run['linkage']])
            
            st.info("""
            **Dendrogram Visualisation**: Shows the hierarchical structure of trajectory clustering.
            - Each leaf represents a trajectory
            - Height indicates dissimilarity between merged clusters
            - Use the slider to cut the dendrogram at different heights (select number of clusters)
            """)
            
            # The hierarchy built once for this run (clustering.build_linkage, linkage per approach);
            # the dendrogram, memberships, cluster-count evaluation and exports all use it
            linkage_matrix = clustering_run['linkage_matrix']
            
            # Create dendrogram visualization
            st.markdown("#### Dendrogram")
            
            # Use scipy to create dendrogram data
            from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
            dendro_data = scipy_dendrogram(
                linkage_matrix,
                labels=[f"T{tid}" for tid in st.session_state.trajectory_ids],
                no_plot=True
            )
            
            # Create plotly dendrogram
            icoord = np.array(dendro_data['icoord'])
            dcoord = np.array(dendro_data['dcoord'])
            colors = dendro_data['color_list']
            labels = dendro_data['ivl']
            
            # Convert matplotlib color codes to Plotly-compatible colors
            color_map = {
                'C0': '#1f77b4', 'C1': '#ff7f0e', 'C2': '#2ca02c', 'C3': '#d62728',
                'C4': '#9467bd', 'C5': '#8c564b', 'C6': '#e377c2', 'C7': '#7f7f7f',
                'C8': '#bcbd22', 'C9': '#17becf', 'b': 'blue', 'g': 'green',
                'r': 'red', 'c': 'cyan', 'm': 'magenta', 'y': 'yellow', 'k': 'black'
            }
            plotly_colors = [color_map.get(c, c) for c in colors]
            
            fig_dendro = go.Figure()
            
            # Add dendrogram lines
            for i, (xi, yi) in enumerate(zip(icoord, dcoord)):
                fig_dendro.add_trace(go.Scatter(
                    x=xi,
                    y=yi,
                    mode='lines',
                    line=dict(color=plotly_colors[i], width=2),
                    hoverinfo='skip',
                    showlegend=False
                ))
            
            # Add labels at bottom
            n_leaves = len(labels)
            x_positions = [5 + i * 10 for i in range(n_leaves)]
            
            fig_dendro.update_layout(
                title=f"Hierarchical Clustering Dendrogram ({clustering.method_label(clustering_run['method'], with_linkage=True)})",
                xaxis=dict(
                    title="Trajectory",
                    tickmode='array',
                    tickvals=x_positions,
                    ticktext=labels,
                    tickangle=-45
                ),
                yaxis=dict(title=f"Merge height ({clustering.DISTANCE_METRICS[clustering_run['method']]} dissimilarity, {run_linkage_label})"),
                height=500,
                hovermode='closest',
                plot_bgcolor='white',
                showlegend=False
            )
            clustering.add_run_header(fig_dendro, clustering_run, "Hierarchical clustering dendrogram")

            st.plotly_chart(fig_dendro, use_container_width=True)
            if run_uninformative:
                st.caption("All merges happen at height zero: the hierarchy exists, but it carries no "
                           "information about which trajectories belong together.")
            
            st.markdown("---")
            st.markdown("#### Cluster Assignment")
            
            # Cluster selection controls
            col1, col2 = st.columns([2, 1])
            n_trajectories = len(st.session_state.trajectory_ids)

            if run_uninformative:
                # One analytically undifferentiated group: requested and actual count are both 1
                n_clusters = 1
                col1.info("All trajectories form **one undifferentiated group**: the selected representation "
                          "gives zero dissimilarity for every pair, so there is no number of clusters to choose "
                          "or suggest.")

            with col1:
              if not run_uninformative:
                # Number of clusters slider
                max_clusters = min(20, n_trajectories - 1)


                n_clusters = st.slider(
                    "Number of clusters",
                    min_value=2,
                    max_value=max_clusters,
                    value=min(3, max_clusters),
                    help="Slide to select how many clusters to create",
                    key="n_clusters_slider"
                )
            
            with col2:
                    # Auto-detect optimal clusters button
                    if not run_uninformative and st.button("Suggest Number of Clusters",
                                 help="Cuts the hierarchy shown above for k = 2–10 and suggests k at the sharpest bend "
                                      "of the within-cluster dissimilarity curve, checked against silhouette scores "
                                      "computed from the original pairwise dissimilarities. A suggestion, not a "
                                      "definitive answer."):
                        with st.spinner("Evaluating cluster counts..."):
                            optimal_k, plot_data = clustering.evaluate_cluster_counts(
                                st.session_state.distance_matrix, linkage_matrix)
                            if optimal_k is not None:
                                st.success(f"Suggested number of clusters: **{optimal_k}** "
                                           f"(cuts of the {run_linkage_label} hierarchy above)")
                                
                                # Display elbow plot
                                fig = make_subplots(rows=1, cols=1, specs=[[{"secondary_y": True}]])
                                
                                fig.add_trace(go.Scatter(x=plot_data["k_values"], y=plot_data["inertias"], mode="lines+markers",
                                    name="Within-cluster dissimilarity", line=dict(color="blue", width=2), marker=dict(size=8)), secondary_y=False)
                                
                                fig.add_trace(go.Scatter(x=plot_data["k_values"], y=plot_data["silhouette_scores"],
                                    mode="lines+markers", name="Silhouette Score", line=dict(color="green", width=2),
                                    marker=dict(size=8)), secondary_y=True)
                                
                                fig.add_vline(x=optimal_k, line=dict(color="red", width=2, dash="dash"),
                                    annotation_text=f"Suggested k={optimal_k}", annotation_position="top")
                                
                                fig.update_xaxes(title_text="Number of Clusters (k)")
                                fig.update_yaxes(title_text="Within-cluster dissimilarity", secondary_y=False)
                                fig.update_yaxes(title_text="Silhouette Score", secondary_y=True)
                                fig.update_layout(hovermode="x unified", height=400)
                                clustering.add_run_header(fig, clustering_run, "Elbow plot (cluster-count evaluation)",
                                                          wrap=60)

                                st.plotly_chart(fig, use_container_width=True)
                            elif plot_data.get('reason') == 'uninformative':
                                st.warning("No number of clusters can be suggested: no cut of this hierarchy "
                                           "gives two or more actual groups.")
                            else:
                                st.warning("Too few trajectories to suggest a number of clusters. Please select manually.")
                
                         
            # Assign clusters by cutting the run's hierarchy (same hierarchy for every cluster count)
            cluster_labels = clustering.cut_hierarchy(linkage_matrix, n_clusters)
            # Actual number of groups in this cut (ties can give fewer than requested); labels are 1..n_actual
            n_actual = int(len(np.unique(cluster_labels)))
            count_text = clustering.cluster_count_text(n_clusters, cluster_labels)

            # Store cluster assignments in session state
            st.session_state.cluster_labels = cluster_labels
            st.session_state.n_clusters = n_clusters

            # Display cluster assignment summary
            st.markdown(f"**Cluster Assignment Summary** ({count_text})")
            
            # Create a dataframe showing cluster assignments
            cluster_df = pd.DataFrame({
                'Trajectory ID': st.session_state.trajectory_ids,
                'Cluster': cluster_labels
            })
            
            # Count trajectories per cluster
            cluster_counts = cluster_df['Cluster'].value_counts().sort_index()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Trajectories per Cluster:**")
                for cluster_id in sorted(cluster_counts.index):
                    count = cluster_counts[cluster_id]
                    st.write(f"• Cluster {cluster_id}: **{count}** trajectories")
            
            with col2:
                # Show cluster assignments table
                st.markdown("**Cluster Assignments:**")
                st.dataframe(
                    cluster_df.sort_values('Cluster'),
                    height=min(300, len(cluster_df) * 35 + 38),
                    use_container_width=True
                )
            
            st.markdown('---')
            if run_uninformative:
                st.info(f"All {n_trajectories} trajectories are in one undifferentiated group "
                        f"({clustering.method_label(clustering_run['method'], with_linkage=True)}).")
            else:
                st.success(f"Assigned {n_trajectories} trajectories to {count_text} "
                           f"({clustering.method_label(clustering_run['method'], with_linkage=True)}).")
            
            # ===========================
            # ANALYSIS TOOLS
            # ===========================
            
            st.markdown('---')
            st.markdown("### Analysis Tools")
            
            st.info("""
            **Advanced Analysis**: Explore cluster quality and trajectory relationships
            - **MDS Visualisation**: Project high-dimensional data to 2D/3D space
            - **Similarity Search**: Find most similar trajectories to a reference
            - **Silhouette Analysis**: Evaluate cluster quality metrics
            """)
            
            # Create tabs for different analysis tools
            analysis_tab1, analysis_tab2, analysis_tab3, analysis_tab4, analysis_tab5 = st.tabs([
                "MDS Visualisation",
                "Similarity Search",
                "Silhouette Analysis",
                "Raw Features",
                "Segment Speeds"
            ])

            interp_labels = st.session_state.get('cluster_labels')
            interp_traj = clustering_run.get('positions')
            interp_ready = interp_labels is not None and interp_traj is not None
            interp_tag = clustering.run_file_tag(clustering_run, st.session_state.n_clusters,
                                                 len(set(interp_labels))) if interp_ready else ''

            # ===========================
            # TAB 4: RAW FEATURE SCATTER
            # ===========================
            with analysis_tab4:
                st.markdown("#### Raw Feature Scatter")
                st.caption("Each point is one trajectory, placed by two raw feature values in their own units and "
                           "coloured by the clusters of this computed run. Unlike MDS axes, these axes can be read "
                           "directly. Features are recomputed from the run's positions, so this view also works "
                           "for Chamfer and DTW runs.")
                if not interp_ready:
                    st.warning("No cluster assignments available yet.")
                else:
                    raw_table = clustering.raw_feature_table(interp_traj, clustering_run['trajectory_ids'],
                                                             interp_labels)
                    chosen = clustering_run.get('features') or []
                    default_x = chosen[0] if chosen else 'avg_speed'
                    default_y = chosen[1] if len(chosen) > 1 else (
                        'sinuosity' if default_x != 'sinuosity' else 'avg_speed')
                    fc1, fc2 = st.columns(2)
                    fmt = lambda f: clustering.FEATURE_SELECTOR_LABELS[f]
                    x_feat = fc1.selectbox("Horizontal axis", clustering.ALL_FEATURES,
                                           index=clustering.ALL_FEATURES.index(default_x), format_func=fmt,
                                           key='raw_scatter_x')
                    y_feat = fc2.selectbox("Vertical axis", clustering.ALL_FEATURES,
                                           index=clustering.ALL_FEATURES.index(default_y), format_func=fmt,
                                           key='raw_scatter_y')
                    missing = raw_table[[x_feat, y_feat]].isna().any(axis=1)
                    if missing.any():
                        st.info(f"Not plotted (no segment with positive elapsed tst): {', '.join(raw_table.index[missing])}")
                    st.plotly_chart(clustering.feature_scatter_figure(
                        clustering_run, raw_table[~missing], x_feat, y_feat, st.session_state.n_clusters,
                        interp_labels), use_container_width=True)
                    st.download_button("Download raw feature values (CSV)",
                                       data=raw_table.to_csv(float_format='%.17g'),
                                       file_name=f"raw_features_{interp_tag}.csv", mime="text/csv",
                                       key='dl_raw_features')

            # ===========================
            # TAB 5: ORDERED SEGMENT SPEEDS
            # ===========================
            with analysis_tab5:
                st.markdown("#### Ordered Segment Speeds")
                st.caption("Speed of every segment (Euclidean step between consecutive positions sorted by tst, "
                           "divided by elapsed tst), plotted at the segment's midpoint. Minimum, maximum and "
                           "average speed do not show when a trajectory brakes or accelerates; this view does. "
                           "Speeds are in m per tst unit; tst is not assumed to be calibrated seconds.")
                if not interp_ready:
                    st.warning("No cluster assignments available yet.")
                else:
                    seg_table = clustering.segment_speed_table(interp_traj, clustering_run['trajectory_ids'],
                                                               interp_labels)
                    seg_clusters = sorted(seg_table['Cluster'].unique())
                    show = st.multiselect("Clusters to show", seg_clusters, default=seg_clusters,
                                          key='segment_speed_clusters')
                    shown = seg_table[seg_table['Cluster'].isin(show)]
                    if shown.empty:
                        st.info("Select at least one cluster.")
                    else:
                        st.plotly_chart(clustering.segment_speed_figure(
                            clustering_run, shown, st.session_state.n_clusters, interp_labels),
                            use_container_width=True)
                    if seg_table['Speed_m_per_tst'].isna().any():
                        st.info("Segments with non-positive elapsed tst have no speed and are left as gaps.")
                    st.download_button("Download segment speeds (CSV)",
                                       data=seg_table.to_csv(index=False, float_format='%.17g'),
                                       file_name=f"segment_speeds_{interp_tag}.csv", mime="text/csv",
                                       key='dl_segment_speeds')

            # ===========================
            # TAB 1: MDS VISUALIZATION
            # ===========================
            with analysis_tab1:
                st.markdown("#### Multidimensional Scaling (MDS)")
                st.markdown("Visualise trajectory clusters in 2D or 3D space based on their pairwise distances.")
                
                # MDS dimension selection
                col1, col2 = st.columns([1, 3])
                with col1:
                    mds_dims = st.radio(
                        "Dimensions",
                        options=[2, 3],
                        index=0,
                        help="Choose 2D or 3D visualisation"
                    )
                
                with col2:
                    if run_uninformative:
                        st.info("No MDS projection is drawn: every pairwise dissimilarity is zero, so all "
                                "trajectories coincide and any spread in a projection would be random.")
                    elif st.button("Generate MDS Plot", help="Click to compute and visualise MDS projection"):
                        with st.spinner(f"Computing {mds_dims}D MDS projection..."):
                            from sklearn.manifold import MDS
                            
                            # Compute MDS
                            mds = MDS(n_components=mds_dims, dissimilarity='precomputed', random_state=42)
                            mds_coords = mds.fit_transform(st.session_state.distance_matrix)
                            
                            # Calculate normalized stress (Kruskal's Stress-1)
                            # This gives values between 0 and 1 (or 0-100%)
                            from scipy.spatial.distance import pdist, squareform
                            mds_distances = squareform(pdist(mds_coords))
                            original_distances = st.session_state.distance_matrix
                            
                            # Kruskal's Stress-1 formula: sqrt(sum((d_orig - d_mds)^2) / sum(d_orig^2))
                            stress_denominator = np.sum(original_distances ** 2)
                            stress_normalized = (np.sqrt(np.sum((original_distances - mds_distances) ** 2) / stress_denominator)
                                                 if stress_denominator > 0 else None)

                            # Create color palette for clusters
                            import plotly.express as px
                            colors = px.colors.qualitative.Plotly[:n_actual]

                            # Create plotly figure
                            if mds_dims == 2:
                                fig_mds = go.Figure()

                                for cluster_id in range(1, n_actual + 1):
                                    mask = cluster_labels == cluster_id
                                    cluster_trajectories = np.array(st.session_state.trajectory_ids)[mask]
                                    
                                    fig_mds.add_trace(go.Scatter(
                                        x=mds_coords[mask, 0],
                                        y=mds_coords[mask, 1],
                                        mode='markers+text',
                                        marker=dict(
                                            size=12,
                                            color=colors[cluster_id - 1],
                                            line=dict(width=1, color='white')
                                        ),
                                        text=[f"T{tid}" for tid in cluster_trajectories],
                                        textposition="top center",
                                        textfont=dict(size=9),
                                        name=f"Cluster {cluster_id}",
                                        hovertemplate='<b>Trajectory %{text}</b><br>Cluster: ' + str(cluster_id) + '<extra></extra>'
                                    ))
                                
                                fig_mds.update_layout(
                                    xaxis_title="MDS Dimension 1",
                                    yaxis_title="MDS Dimension 2",
                                    height=600,
                                    hovermode='closest',
                                    showlegend=True
                                )
                                
                            else:  # 3D
                                fig_mds = go.Figure()

                                for cluster_id in range(1, n_actual + 1):
                                    mask = cluster_labels == cluster_id
                                    cluster_trajectories = np.array(st.session_state.trajectory_ids)[mask]

                                    fig_mds.add_trace(go.Scatter3d(
                                        x=mds_coords[mask, 0],
                                        y=mds_coords[mask, 1],
                                        z=mds_coords[mask, 2],
                                        mode='markers+text',
                                        marker=dict(
                                            size=8,
                                            color=colors[cluster_id - 1],
                                            line=dict(width=1, color='white')
                                        ),
                                        text=[f"T{tid}" for tid in cluster_trajectories],
                                        textposition="top center",
                                        textfont=dict(size=8),
                                        name=f"Cluster {cluster_id}",
                                        hovertemplate='<b>Trajectory %{text}</b><br>Cluster: ' + str(cluster_id) + '<extra></extra>'
                                    ))
                                
                                fig_mds.update_layout(
                                    scene=dict(
                                        xaxis_title="MDS Dimension 1",
                                        yaxis_title="MDS Dimension 2",
                                        zaxis_title="MDS Dimension 3"
                                    ),
                                    height=700,
                                    hovermode='closest',
                                    showlegend=True
                                )
                            
                            clustering.add_run_header(fig_mds, clustering_run, f"{mds_dims}D MDS projection",
                                                      n_clusters, cluster_labels)
                            st.plotly_chart(fig_mds, use_container_width=True)
                            st.caption("MDS places the trajectories so that their distances approximate the pairwise "
                                       "dissimilarities. The axes are embedding dimensions with arbitrary orientation; "
                                       "they are not the original feature, coordinate or time axes.")
                            st.success(f"{mds_dims}D MDS projection computed successfully!")
                            if stress_normalized is None:
                                st.info("**Normalised Stress (Kruskal's Stress-1)**: unavailable (all pairwise "
                                        "dissimilarities are zero).")
                            else:
                                st.info(f"**Normalised Stress (Kruskal's Stress-1)**: {stress_normalized:.4f} ({stress_normalized*100:.2f}%) — Lower is better: <0.05 (5%) excellent, <0.10 (10%) good, <0.20 (20%) acceptable")
            
            # ===========================
            # TAB 2: SIMILARITY SEARCH
            # ===========================
            with analysis_tab2:
                st.markdown("#### Top-K Similar Trajectories")
                st.markdown("Find trajectories most similar to a selected reference trajectory.")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Select reference trajectory
                    reference_idx = st.selectbox(
                        "Select reference trajectory",
                        options=range(len(st.session_state.trajectory_ids)),
                        format_func=lambda i: f"Trajectory {st.session_state.trajectory_ids[i]} (Cluster {cluster_labels[i]})",
                        help="Choose a trajectory to find similar ones"
                    )
                
                with col2:
                    # Select number of similar trajectories to show
                    k_similar = st.slider(
                        "Number of similar trajectories (K)",
                        min_value=1,
                        max_value=min(20, len(st.session_state.trajectory_ids) - 1),
                        value=5,
                        help="How many similar trajectories to display"
                    )
                
                if run_uninformative:
                    st.info("Every trajectory is at dissimilarity zero from the reference, so any ranking of "
                            "similar trajectories would be arbitrary.")
                elif st.button("Find Similar Trajectories"):
                    with st.spinner("Searching for similar trajectories..."):
                        # Get distances from reference trajectory to all others
                        distances = st.session_state.distance_matrix[reference_idx].copy()
                        
                        # Set distance to self as infinity to exclude it
                        distances[reference_idx] = np.inf
                        
                        # Find K most similar (smallest distances)
                        similar_indices = np.argsort(distances)[:k_similar]
                        
                        # Create results dataframe
                        results_df = pd.DataFrame({
                            'Rank': range(1, k_similar + 1),
                            'Trajectory ID': [st.session_state.trajectory_ids[i] for i in similar_indices],
                            'Cluster': [cluster_labels[i] for i in similar_indices],
                            'Distance': distances[similar_indices],
                            'Similarity Score': 1 / (1 + distances[similar_indices])  # Convert distance to similarity
                        })
                        
                        # Display reference info
                        ref_tid = st.session_state.trajectory_ids[reference_idx]
                        ref_cluster = cluster_labels[reference_idx]
                        
                        st.markdown(f"**Reference Trajectory**: T{ref_tid} (Cluster {ref_cluster})")
                        st.markdown(f"**Top {k_similar} Most Similar Trajectories:**")
                        
                        # Format and display results
                        st.dataframe(
                            results_df.style.format({
                                'Distance': '{:.4f}',
                                'Similarity Score': '{:.4f}'
                            }).background_gradient(subset=['Similarity Score'], cmap='Greens'),
                            use_container_width=True,
                            height=min(400, len(results_df) * 35 + 38)
                        )
                        
                        # Cluster distribution analysis
                        same_cluster = sum(results_df['Cluster'] == ref_cluster)
                        st.markdown(f"**Cluster Analysis**: {same_cluster}/{k_similar} similar trajectories are in the same cluster as the reference")
                        
                        if same_cluster == k_similar:
                            st.success("All similar trajectories are in the same cluster - excellent clustering!")
                        elif same_cluster >= k_similar * 0.7:
                            st.info("Most similar trajectories are in the same cluster - good clustering quality")
                        else:
                            st.warning("Many similar trajectories are in different clusters - consider adjusting cluster count")
            
            # ===========================
            # TAB 3: SILHOUETTE ANALYSIS
            # ===========================
            with analysis_tab3:
                st.markdown("#### Silhouette Analysis")
                st.markdown("Evaluate cluster quality using silhouette coefficients. Values range from -1 to 1:")
                st.markdown("- **Close to 1**: Well-clustered, far from neighboring clusters")
                st.markdown("- **Close to 0**: Near the decision boundary between clusters")
                st.markdown("- **Negative**: Possibly assigned to wrong cluster")
                
                if not 2 <= n_actual <= n_trajectories - 1:
                    st.info("Silhouette score: **unavailable**. It is defined only for at least two actual groups "
                            "and fewer groups than trajectories; this cut has "
                            f"{n_actual} group{'s' if n_actual != 1 else ''}"
                            + (" because the selected representation does not distinguish the trajectories."
                               if run_uninformative else "."))
                elif st.button("Calculate Silhouette Scores"):
                    with st.spinner("Computing silhouette analysis..."):
                        from sklearn.metrics import silhouette_score, silhouette_samples
                        
                        # Compute silhouette scores
                        # Convert distance matrix to similarity for silhouette calculation
                        overall_score = silhouette_score(st.session_state.distance_matrix, cluster_labels, metric='precomputed')
                        sample_scores = silhouette_samples(st.session_state.distance_matrix, cluster_labels, metric='precomputed')
                        
                        # Display overall score
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Overall Silhouette Score", f"{overall_score:.4f}")
                        with col2:
                            st.metric("Number of Clusters", n_actual)
                        with col3:
                            avg_cluster_size = len(cluster_labels) / n_actual
                            st.metric("Avg Cluster Size", f"{avg_cluster_size:.1f}")
                        
                        # Quality interpretation
                        if overall_score > 0.7:
                            st.success("**Excellent** clustering structure!")
                        elif overall_score > 0.5:
                            st.success("**Good** clustering quality")
                        elif overall_score > 0.3:
                            st.info("**Moderate** clustering quality")
                        else:
                            st.warning("**Poor** clustering - consider different parameters")
                        
                        st.markdown("---")
                        st.markdown("**Per-Cluster Silhouette Scores:**")
                        
                        # Create per-cluster analysis
                        cluster_stats = []
                        for cluster_id in range(1, n_actual + 1):
                            mask = cluster_labels == cluster_id
                            cluster_scores = sample_scores[mask]
                            
                            cluster_stats.append({
                                'Cluster': cluster_id,
                                'Size': mask.sum(),
                                'Mean Score': cluster_scores.mean(),
                                'Min Score': cluster_scores.min(),
                                'Max Score': cluster_scores.max(),
                                'Std Dev': cluster_scores.std()
                            })
                        
                        cluster_stats_df = pd.DataFrame(cluster_stats)
                        
                        # Display cluster statistics
                        st.dataframe(
                            cluster_stats_df.style.format({
                                'Mean Score': '{:.4f}',
                                'Min Score': '{:.4f}',
                                'Max Score': '{:.4f}',
                                'Std Dev': '{:.4f}'
                            }).background_gradient(subset=['Mean Score'], cmap='RdYlGn'),
                            use_container_width=True
                        )
                        
                        # Create silhouette plot
                        import plotly.express as px
                        colors = px.colors.qualitative.Plotly[:n_actual]
                        
                        fig_silhouette = go.Figure()
                        
                        y_lower = 10
                        for cluster_id in range(1, n_actual + 1):
                            mask = cluster_labels == cluster_id
                            cluster_scores = sample_scores[mask]
                            cluster_scores.sort()
                            
                            y_upper = y_lower + len(cluster_scores)
                            
                            fig_silhouette.add_trace(go.Bar(
                                x=cluster_scores,
                                y=list(range(y_lower, y_upper)),
                                orientation='h',
                                name=f"Cluster {cluster_id}",
                                marker=dict(color=colors[cluster_id - 1]),
                                hovertemplate='Silhouette Score: %{x:.4f}<extra></extra>'
                            ))
                            
                            y_lower = y_upper + 10
                        
                        # Add vertical line for overall average
                        fig_silhouette.add_vline(
                            x=overall_score,
                            line_dash="dash",
                            line_color="red",
                            annotation_text=f"Overall Average: {overall_score:.4f}",
                            annotation_position="top right"
                        )
                        
                        fig_silhouette.update_layout(
                            xaxis_title="Silhouette Coefficient",
                            yaxis_title="Trajectory Index (grouped by cluster)",
                            height=max(400, n_trajectories * 3),
                            showlegend=True,
                            barmode='overlay'
                        )
                        
                        clustering.add_run_header(fig_silhouette, clustering_run, "Silhouette plot", n_clusters, cluster_labels)
                        st.plotly_chart(fig_silhouette, use_container_width=True)
                        
                        # Identify problematic trajectories
                        negative_scores = sample_scores < 0
                        if negative_scores.any():
                            st.warning(f"**{negative_scores.sum()} trajectories** have negative silhouette scores (possibly misclassified)")
                            
                            problematic_df = pd.DataFrame({
                                'Trajectory ID': np.array(st.session_state.trajectory_ids)[negative_scores],
                                'Cluster': cluster_labels[negative_scores],
                                'Silhouette Score': sample_scores[negative_scores]
                            }).sort_values('Silhouette Score')
                            
                            with st.expander("Show problematic trajectories"):
                                st.dataframe(
                                    problematic_df.style.format({'Silhouette Score': '{:.4f}'}),
                                    use_container_width=True
                                )
                        else:
                            st.success("All trajectories have positive silhouette scores!")
            
            st.markdown('---')
            st.success("Step 5 analysis tools are ready! Use the tabs above to explore your clusters.")
            
            # ===========================
            # CLUSTER VISUALIZATIONS
            # ===========================
            
            st.markdown('---')
            st.markdown("### Cluster Visualisations")
            
            st.info("""
            **Visualise Trajectories by Cluster**: See how trajectories are grouped spatially and temporally
            - **2D Trajectory Plots**: View trajectories coloured by cluster assignment
            - **3D Spatiotemporal View**: Explore X, Y, Time dimensions with cluster colours
            - **Cluster Comparison**: Compare individual clusters side-by-side
            """)
            
            # Create tabs for different visualization types
            viz_tab1, viz_tab2, viz_tab3 = st.tabs([
                "2D Spatial View", 
                "3D Spatiotemporal View", 
                "Cluster Comparison"
            ])
            
            # ===========================
            # TAB 1: 2D SPATIAL VIEW
            # ===========================
            with viz_tab1:
                st.markdown("#### 2D Trajectory Visualisation by Cluster")
                st.markdown("All trajectories plotted in X-Y space, coloured by cluster assignment.")
                
                # Check if trajectory data is available
                if 'trajectories' not in st.session_state or st.session_state.trajectories is None:
                    st.warning("No trajectory data available. Please compute the distance matrix first in Step 3.")
                elif 'cluster_labels' not in st.session_state or st.session_state.cluster_labels is None:
                    st.warning("No cluster assignments available. Please assign clusters using the slider above.")
                elif st.button("Generate 2D Cluster Plot", key="btn_2d_cluster"):
                    with st.spinner("Generating 2D visualisation..."):
                        import plotly.express as px
                        
                        # Get cluster data from session state
                        cluster_labels = st.session_state.cluster_labels
                        n_clusters = st.session_state.n_clusters
                        
                        # Create trajectory dictionary mapping
                        trajectories_dict = {tid: traj for tid, traj in zip(st.session_state.trajectory_ids, st.session_state.trajectories)}
                        
                        # Get unique cluster IDs that actually exist in the data
                        unique_clusters = sorted(np.unique(cluster_labels))
                        
                        # Create color palette based on actual number of clusters
                        colors = px.colors.qualitative.Plotly[:len(unique_clusters)]
                        
                        # Pitch as selected under "Select Course Type" (plain axes for No selection)
                        fig_2d = create_pitch_figure(st.session_state.court_type)
                        n_court_traces = len(fig_2d.data)
                        
                        # Plot each cluster (only clusters that actually exist)
                        for idx, cluster_id in enumerate(unique_clusters):
                            mask = cluster_labels == cluster_id
                            cluster_trajectory_ids = np.array(st.session_state.trajectory_ids)[mask]
                            
                            for tid in cluster_trajectory_ids:
                                # Get trajectory data
                                traj_data = trajectories_dict[tid]
                                
                                # Add trajectory line and markers
                                fig_2d.add_trace(go.Scatter(
                                    x=traj_data[:, 0],  # X coordinates
                                    y=traj_data[:, 1],  # Y coordinates
                                    mode='lines+markers',
                                    name=f"T{tid} (C{cluster_id})",
                                    line=dict(color=colors[idx], width=2),
                                    marker=dict(
                                        size=[4] * (len(traj_data) - 1) + [0],  # Hide last marker
                                        color=colors[idx]
                                    ),
                                    legendgroup=f"cluster_{cluster_id}",
                                    hovertemplate=f'<b>Trajectory {tid}</b><br>Cluster: {cluster_id}<br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<extra></extra>'
                                ))
                                
                                # Add arrow at the end
                                if len(traj_data) >= 2:
                                    dx = traj_data[-1, 0] - traj_data[-2, 0]
                                    dy = traj_data[-1, 1] - traj_data[-2, 1]
                                    angle = np.degrees(np.arctan2(dx, dy))
                                    
                                    fig_2d.add_trace(go.Scatter(
                                        x=[traj_data[-1, 0]],
                                        y=[traj_data[-1, 1]],
                                        mode='markers',
                                        marker=dict(
                                            symbol='arrow',
                                            color=colors[idx],
                                            size=15,
                                            angle=angle
                                        ),
                                        legendgroup=f"cluster_{cluster_id}",
                                        showlegend=False,
                                        hoverinfo='skip'
                                    ))
                        
                        fit_axes_to_data(fig_2d, [v for t in fig_2d.data[n_court_traces:] for v in t.x],
                                         [v for t in fig_2d.data[n_court_traces:] for v in t.y])
                        fig_2d.update_layout(
                            height=900,
                            hovermode='closest',
                            showlegend=True,
                            legend=dict(
                                title="Trajectories",
                                yanchor="top",
                                y=0.99,
                                xanchor="left",
                                x=1.01
                            ),
                            uirevision='constant'
                        )
                        
                        clustering.add_run_header(fig_2d, clustering_run, "2D spatial view (x, y)", n_clusters, cluster_labels)
                        render_interactive_chart(fig_2d)
                        
                        # Cluster statistics
                        st.markdown("**Cluster Distribution:**")
                        col1, col2, col3 = st.columns(3)
                        
                        for i, cluster_id in enumerate(range(1, n_actual + 1)):
                            count = (cluster_labels == cluster_id).sum()
                            with [col1, col2, col3][i % 3]:
                                st.metric(
                                    f"Cluster {cluster_id}",
                                    f"{count} trajectories",
                                    delta=f"{count/len(cluster_labels)*100:.1f}%"
                                )
            
            # ===========================
            # TAB 2: 3D SPATIOTEMPORAL VIEW
            # ===========================
            with viz_tab2:
                st.markdown("#### 3D Spatiotemporal Visualisation")
                st.markdown("Trajectories in 3D space (X, Y, Time), coloured by cluster.")
                
                # Check if trajectory data is available
                if 'trajectories' not in st.session_state or st.session_state.trajectories is None:
                    st.warning("No trajectory data available. Please compute the distance matrix first in Step 3.")
                elif 'cluster_labels' not in st.session_state or st.session_state.cluster_labels is None:
                    st.warning("No cluster assignments available. Please assign clusters using the slider above.")
                else:
                    if st.button("Regenerate 3D Plot", key="btn_3d_cluster"):
                        # Clear the cached plot to force regeneration
                        if 'fig_3d_cluster' in st.session_state:
                            del st.session_state.fig_3d_cluster
                    
                    # Regenerate whenever the run, the cluster cut or the pitch background changed
                    fig_3d_key = (clustering_run['run_id'], int(st.session_state.n_clusters),
                                  st.session_state.court_type, st.session_state.get('show_court_background', True))
                    if st.session_state.get('fig_3d_cluster_key') != fig_3d_key:
                        st.session_state.pop('fig_3d_cluster', None)
                    # Generate plot on first load or if regenerate button was clicked
                    if 'fig_3d_cluster' not in st.session_state:
                        with st.spinner("Generating 3D spatiotemporal visualisation..."):
                            import plotly.express as px
                            
                            # Get cluster data from session state
                            cluster_labels = st.session_state.cluster_labels
                            n_clusters = st.session_state.n_clusters
                            
                            # Create trajectory dictionary mapping
                            trajectories_dict = {tid: traj for tid, traj in zip(st.session_state.trajectory_ids, st.session_state.trajectories)}
                            
                            # Get unique cluster IDs that actually exist in the data
                            unique_clusters = sorted(np.unique(cluster_labels))
                            
                            # Create color palette based on actual number of clusters
                            colors = px.colors.qualitative.Plotly[:len(unique_clusters)]
                            
                            fig_3d = go.Figure()
                            # Pitch as selected under "Select Course Type"; none for No selection or a hidden background
                            court_3d = (st.session_state.court_type
                                        if st.session_state.get('show_court_background', True) else 'No selection')
                            court_extent = None  # (x_min, x_max, y_min, y_max) of a drawn pitch
                            
                            def add_court_line_3d(x0, y0, x1, y1, color='white', width=2):
                                fig_3d.add_trace(go.Scatter3d(
                                    x=[x0, x1], y=[y0, y1], z=[0, 0], mode='lines',
                                    line=dict(color=color, width=width), showlegend=False, hoverinfo='skip'))
                            
                            def add_court_surface_3d(x0, x1, y0, y1, colour, name):
                                fig_3d.add_trace(go.Surface(
                                    x=np.array([[x0, x1], [x0, x1]]), y=np.array([[y0, y0], [y1, y1]]), z=np.zeros((2, 2)),
                                    colorscale=[[0, colour], [1, colour]], showscale=False, opacity=0.7, name=name,
                                    hoverinfo='skip', showlegend=False))
                            
                            if court_3d == 'Football':
                                dims = get_court_dimensions('Football')
                                pw, ph = dims['width'], dims['height']
                                add_court_surface_3d(0, pw, 0, ph, '#3a7d44', 'Football Pitch')
                                for x0, y0, x1, y1 in ((0, 0, pw, 0), (0, ph, pw, ph), (0, 0, 0, ph), (pw, 0, pw, ph),
                                                       (pw / 2, 0, pw / 2, ph)):
                                    add_court_line_3d(x0, y0, x1, y1, width=3)
                                court_extent = (0, pw, 0, ph)
                            elif court_3d == 'Tennis':
                                court_width, court_length, doubles_width = 8.23, 23.77, 10.97
                                alley = (doubles_width - court_width) / 2
                                add_court_surface_3d(-alley, court_width + alley, 0, court_length, '#2ECC71', 'Tennis Court')
                                for x0, y0, x1, y1 in ((-alley, 0, court_width + alley, 0),
                                                       (-alley, court_length, court_width + alley, court_length),
                                                       (-alley, 0, -alley, court_length),
                                                       (court_width + alley, 0, court_width + alley, court_length)):
                                    add_court_line_3d(x0, y0, x1, y1, width=3)
                                net_position = court_length / 2
                                service_bottom, service_top = net_position - 6.40, net_position + 6.40
                                for x0, y0, x1, y1 in ((0, 0, 0, court_length), (court_width, 0, court_width, court_length),
                                                       (-alley, net_position, court_width + alley, net_position),
                                                       (0, service_bottom, court_width, service_bottom),
                                                       (0, service_top, court_width, service_top),
                                                       (court_width / 2, service_bottom, court_width / 2, service_top)):
                                    add_court_line_3d(x0, y0, x1, y1)
                                court_extent = (-alley, court_width + alley, 0, court_length)
                            
                            # Plot each cluster in 3D (only clusters that actually exist)
                            for idx, cluster_id in enumerate(unique_clusters):
                                mask = cluster_labels == cluster_id
                                cluster_trajectory_ids = np.array(st.session_state.trajectory_ids)[mask]
                            
                                for tid in cluster_trajectory_ids:
                                    traj_data = trajectories_dict[tid]
                                    
                                    # Create time dimension (assuming equal time steps)
                                    time_steps = np.arange(len(traj_data))
                                    
                                    fig_3d.add_trace(go.Scatter3d(
                                        x=traj_data[:, 0],  # X
                                        y=traj_data[:, 1],  # Y
                                        z=time_steps,        # Time
                                        mode='lines+markers',
                                        name=f"T{tid} (C{cluster_id})",
                                        line=dict(color=colors[idx], width=3),
                                        marker=dict(size=3, color=colors[idx]),
                                        legendgroup=f"cluster_{cluster_id}",
                                        hovertemplate=f'<b>Trajectory {tid}</b><br>Cluster: {cluster_id}<br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<br>Time: %{{z}}<extra></extra>'
                                    ))
                        
                            # Fit x/y to the displayed trajectories (plus the pitch, if drawn) with equal scales
                            pts = np.vstack([trajectories_dict[tid][:, :2] for tid in st.session_state.trajectory_ids])
                            x_lo, x_hi = float(np.nanmin(pts[:, 0])), float(np.nanmax(pts[:, 0]))
                            y_lo, y_hi = float(np.nanmin(pts[:, 1])), float(np.nanmax(pts[:, 1]))
                            if court_extent is not None:
                                x_lo, x_hi = min(x_lo, court_extent[0]), max(x_hi, court_extent[1])
                                y_lo, y_hi = min(y_lo, court_extent[2]), max(y_hi, court_extent[3])
                            pad = max(0.05 * max(x_hi - x_lo, y_hi - y_lo), 0.5)
                            x_range_3d, y_range_3d = [x_lo - pad, x_hi + pad], [y_lo - pad, y_hi + pad]
                            span_x, span_y = x_range_3d[1] - x_range_3d[0], y_range_3d[1] - y_range_3d[0]
                            longest = max(span_x, span_y)
                            aspect_3d = dict(x=2 * span_x / longest, y=2 * span_y / longest, z=1)

                            fig_3d.update_layout(
                                scene=dict(
                                    xaxis_title="X Coordinate (m)",
                                    yaxis_title="Y Coordinate (m)",
                                    zaxis_title="Time Step",
                                    camera=dict(
                                        eye=dict(x=1.3, y=-1.3, z=1.0),
                                        center=dict(x=0, y=0, z=0)
                                    ),
                                    xaxis=dict(range=x_range_3d),
                                    yaxis=dict(range=y_range_3d),
                                    aspectmode='manual',
                                    # Equal x/y spatial scales; time axis scaled for readability
                                    aspectratio=aspect_3d
                                ),
                                height=900,
                                margin=dict(l=0, r=0, t=50, b=50),
                                hovermode='closest',
                                showlegend=True,
                                legend=dict(
                                    title="Trajectories",
                                    yanchor="top",
                                    y=1.0,
                                    xanchor="left",
                                    x=0.85,
                                    bgcolor="rgba(255, 255, 255, 0.9)"
                                )
                            )
                            
                            clustering.add_run_header(fig_3d, clustering_run, "3D spatiotemporal view (x, y and observation order)", n_clusters, cluster_labels)
                        # Store in session state
                        st.session_state.fig_3d_cluster = fig_3d
                        st.session_state.fig_3d_cluster_key = fig_3d_key
                    
                    # Display the plot (always, since it now auto-generates)
                    render_interactive_chart(st.session_state.fig_3d_cluster)
                    st.success("3D visualisation generated! Rotate and zoom to explore the spatiotemporal patterns.")            # ===========================
            # TAB 3: CLUSTER COMPARISON
            # ===========================
            with viz_tab3:
                st.markdown("#### Individual Cluster Analysis")
                st.markdown("View and compare individual clusters in detail.")
                
                # Check if trajectory data is available
                if 'trajectories' not in st.session_state or st.session_state.trajectories is None:
                    st.warning("No trajectory data available. Please compute the distance matrix first in Step 3.")
                elif 'cluster_labels' not in st.session_state or st.session_state.cluster_labels is None:
                    st.warning("No cluster assignments available. Please assign clusters using the slider above.")
                else:
                    # Get cluster data from session state
                    cluster_labels = st.session_state.cluster_labels
                    n_clusters = st.session_state.n_clusters
                    
                    # Get unique cluster IDs that actually exist in the data
                    unique_clusters = sorted(np.unique(cluster_labels))
                    
                    # Cluster selection
                    selected_clusters = st.multiselect(
                        "Select clusters to visualise",
                        options=unique_clusters,
                        default=[unique_clusters[0]] if len(unique_clusters) >= 1 else [],
                        format_func=lambda x: f"Cluster {x} ({(cluster_labels == x).sum()} trajectories)",
                        help="Select one or more clusters to visualise"
                    )
                    
                    if selected_clusters:
                        view_mode = st.radio(
                            "View mode",
                            options=["Overlay", "Side-by-side"],
                            horizontal=True,
                            help="Overlay: all clusters on one plot | Side-by-side: separate subplots"
                        )
                        
                        if st.button("Visualise Selected Clusters", key="btn_cluster_compare"):
                            with st.spinner("Generating cluster comparison..."):
                                import plotly.express as px
                                
                                # Create trajectory dictionary mapping
                                trajectories_dict = {tid: traj for tid, traj in zip(st.session_state.trajectory_ids, st.session_state.trajectories)}
                                
                                # Create color mapping for actual clusters
                                cluster_to_idx = {cid: idx for idx, cid in enumerate(unique_clusters)}
                                colors = px.colors.qualitative.Plotly[:len(unique_clusters)]
                                
                                if view_mode == "Overlay":
                                    # Single plot with selected clusters on the selected pitch (or plain axes)
                                    fig_compare = create_pitch_figure(st.session_state.court_type)
                                    n_court_traces = len(fig_compare.data)
                                    
                                    for cluster_id in selected_clusters:
                                        mask = cluster_labels == cluster_id
                                        cluster_trajectory_ids = np.array(st.session_state.trajectory_ids)[mask]
                                        color_idx = cluster_to_idx[cluster_id]
                                        
                                        for tid in cluster_trajectory_ids:
                                            traj_data = trajectories_dict[tid]
                                            
                                            # Add trajectory line and markers
                                            fig_compare.add_trace(go.Scatter(
                                                x=traj_data[:, 0],
                                                y=traj_data[:, 1],
                                                mode='lines+markers',
                                                name=f"T{tid} (C{cluster_id})",
                                                line=dict(color=colors[color_idx], width=2),
                                                marker=dict(
                                                    size=[4] * (len(traj_data) - 1) + [0],  # Hide last marker
                                                    color=colors[color_idx]
                                                ),
                                                legendgroup=f"cluster_{cluster_id}",
                                                hovertemplate=f'<b>Trajectory {tid}</b><br>Cluster: {cluster_id}<br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<extra></extra>'
                                            ))
                                            
                                            # Add arrow at the end
                                            if len(traj_data) >= 2:
                                                dx = traj_data[-1, 0] - traj_data[-2, 0]
                                                dy = traj_data[-1, 1] - traj_data[-2, 1]
                                                angle = np.degrees(np.arctan2(dx, dy))
                                                
                                                fig_compare.add_trace(go.Scatter(
                                                    x=[traj_data[-1, 0]],
                                                    y=[traj_data[-1, 1]],
                                                    mode='markers',
                                                    marker=dict(
                                                        symbol='arrow',
                                                        color=colors[color_idx],
                                                        size=15,
                                                        angle=angle
                                                    ),
                                                    legendgroup=f"cluster_{cluster_id}",
                                                    showlegend=False,
                                                    hoverinfo='skip'
                                                ))
                                    
                                    fit_axes_to_data(fig_compare,
                                                     [v for t in fig_compare.data[n_court_traces:] for v in t.x],
                                                     [v for t in fig_compare.data[n_court_traces:] for v in t.y])
                                    fig_compare.update_layout(
                                        height=900,
                                        hovermode='closest',
                                        showlegend=True,
                                        uirevision='constant'
                                    )
                                    
                                    clustering.add_run_header(fig_compare, clustering_run, f"Cluster comparison: Overlay view (clusters {', '.join(map(str, selected_clusters))})", n_clusters, cluster_labels)
                                    render_interactive_chart(fig_compare)
                                    
                                else:  # Side-by-side: one figure per cluster, each fitted to its own trajectories
                                    side_cols = st.columns(min(2, len(selected_clusters)))
                                    for idx, cluster_id in enumerate(selected_clusters):
                                        color_idx = cluster_to_idx[cluster_id]
                                        fig_cluster = create_pitch_figure(st.session_state.court_type)
                                        n_court_traces = len(fig_cluster.data)
                                        mask = cluster_labels == cluster_id
                                        for tid in np.array(st.session_state.trajectory_ids)[mask]:
                                            traj_data = trajectories_dict[tid]
                                            fig_cluster.add_trace(go.Scatter(
                                                x=traj_data[:, 0], y=traj_data[:, 1], mode='lines+markers',
                                                name=f"T{tid}", line=dict(color=colors[color_idx], width=2),
                                                marker=dict(size=[4] * (len(traj_data) - 1) + [0], color=colors[color_idx]),
                                                legendgroup=f"traj_{tid}", showlegend=False,
                                                hovertemplate=f'<b>Trajectory {tid}</b><br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<extra></extra>'))
                                            if len(traj_data) >= 2:
                                                dx = traj_data[-1, 0] - traj_data[-2, 0]
                                                dy = traj_data[-1, 1] - traj_data[-2, 1]
                                                fig_cluster.add_trace(go.Scatter(
                                                    x=[traj_data[-1, 0]], y=[traj_data[-1, 1]], mode='markers',
                                                    marker=dict(symbol='arrow', color=colors[color_idx], size=12,
                                                                angle=np.degrees(np.arctan2(dx, dy))),
                                                    legendgroup=f"traj_{tid}", showlegend=False, hoverinfo='skip'))
                                        fit_axes_to_data(fig_cluster,
                                                         [v for t in fig_cluster.data[n_court_traces:] for v in t.x],
                                                         [v for t in fig_cluster.data[n_court_traces:] for v in t.y])
                                        fig_cluster.update_layout(
                                            height=650, hovermode='closest', uirevision=f'cluster-{cluster_id}')
                                        with side_cols[idx % len(side_cols)]:
                                            clustering.add_run_header(fig_cluster, clustering_run, f"Cluster {cluster_id} ({int(mask.sum())} trajectories): 2D spatial view", n_clusters, cluster_labels, wrap=60)
                                            render_interactive_chart(fig_cluster)
                                
                                # Cluster statistics
                                st.markdown("---")
                                st.markdown("**Selected Cluster Statistics:**")
                                
                                stats_data = []
                                for cluster_id in selected_clusters:
                                    mask = cluster_labels == cluster_id
                                    cluster_tids = np.array(st.session_state.trajectory_ids)[mask]
                                    
                                    # Calculate average trajectory length
                                    avg_length = np.mean([len(trajectories_dict[tid]) for tid in cluster_tids])
                                    
                                    # Calculate spatial extent (bounding box)
                                    all_points = np.vstack([trajectories_dict[tid] for tid in cluster_tids])
                                    x_range = all_points[:, 0].max() - all_points[:, 0].min()
                                    y_range = all_points[:, 1].max() - all_points[:, 1].min()
                                    
                                    stats_data.append({
                                        'Cluster': cluster_id,
                                        'Trajectories': len(cluster_tids),
                                        'Avg Length': f"{avg_length:.1f}",
                                        'X Range': f"{x_range:.2f}",
                                        'Y Range': f"{y_range:.2f}",
                                        'Spatial Area': f"{x_range * y_range:.2f}"
                                    })
                                
                                stats_df = pd.DataFrame(stats_data)
                                st.dataframe(stats_df, use_container_width=True)
                    
                    else:
                        st.info("Select one or more clusters above to visualise and compare them.")
            
            st.markdown('---')
            st.success("Step 6 cluster visualisations complete! Explore your clustered trajectories above.")
            
            # ===========================
            # EXPORT & SUMMARY
            # ===========================
            
            st.markdown('---')
            st.markdown("### Export & Summary")
            
            st.info("""
            **Final Step**: Export your results and view comprehensive analysis summary
            - **Export Cluster Assignments**: Download cluster labels as CSV
            - **Export Distance Matrix**: Download pairwise distances
            - **Analysis Summary**: View complete statistics and methodology
            """)
            
            # Create tabs for export and summary
            export_tab1, export_tab2, export_tab3 = st.tabs([
                "Export Data", 
                "Analysis Summary", 
                "Documentation"
            ])
            
            # ===========================
            # TAB 1: EXPORT DATA
            # ===========================
            with export_tab1:
                st.markdown("#### Export Analysis Results")
                st.markdown("Download your clustering results and data for further analysis.")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Cluster Assignments**")
                    st.markdown("Export trajectory-to-cluster mappings")
                    
                    # Create cluster assignments dataframe
                    cluster_export_df = pd.DataFrame({
                        'Trajectory_ID': st.session_state.trajectory_ids,
                        'Cluster': cluster_labels,
                        'Cluster_Size': [sum(cluster_labels == c) for c in cluster_labels]
                    })
                    
                    # Add trajectory length if available
                    if 'trajectories' in st.session_state and st.session_state.trajectories is not None:
                        cluster_export_df['Trajectory_Length'] = [len(traj) for traj in st.session_state.trajectories]
                    
                    # Preview
                    st.dataframe(cluster_export_df.head(10), use_container_width=True)
                    
                    # Download button
                    csv_clusters = cluster_export_df.to_csv(index=False)
                    st.download_button(
                        label="Download Cluster Assignments (CSV)",
                        data=csv_clusters,
                        file_name=f"cluster_assignments_{clustering.run_file_tag(clustering_run, n_clusters, n_actual)}.csv",
                        mime="text/csv",
                        help="Download complete cluster assignments"
                    )
                
                with col2:
                    st.markdown("**Distance Matrix**")
                    st.markdown("Export pairwise trajectory distances")
                    
                    # Create distance matrix dataframe
                    distance_df = pd.DataFrame(
                        st.session_state.distance_matrix,
                        index=st.session_state.trajectory_ids,
                        columns=st.session_state.trajectory_ids
                    )
                    
                    # Preview
                    st.dataframe(distance_df.iloc[:5, :5], use_container_width=True)
                    
                    # Download button
                    csv_distances = distance_df.to_csv(float_format='%.17g')
                    st.download_button(
                        label="Download Distance Matrix (CSV)",
                        data=csv_distances,
                        file_name=f"distance_matrix_{clustering.run_file_tag(clustering_run, n_clusters, n_actual)}.csv",
                        mime="text/csv",
                        help="Download full pairwise distance matrix"
                    )
                
                st.markdown("---")
                st.markdown("**Additional Exports**")
                
                col3, col4 = st.columns(2)
                
                with col3:
                    # Export cluster statistics
                    stats_data = []
                    for cluster_id in range(1, n_actual + 1):
                        mask = cluster_labels == cluster_id
                        cluster_tids = np.array(st.session_state.trajectory_ids)[mask]
                        
                        stats_entry = {
                            'Cluster': cluster_id,
                            'Size': len(cluster_tids),
                            'Percentage': f"{len(cluster_tids)/len(cluster_labels)*100:.1f}%",
                            'Trajectory_IDs': ','.join(map(str, cluster_tids))
                        }
                        
                        # Add spatial stats if trajectories available
                        if 'trajectories' in st.session_state and st.session_state.trajectories is not None:
                            trajectories_dict = {tid: traj for tid, traj in zip(st.session_state.trajectory_ids, st.session_state.trajectories)}
                            avg_length = np.mean([len(trajectories_dict[tid]) for tid in cluster_tids])
                            stats_entry['Avg_Trajectory_Length'] = f"{avg_length:.1f}"
                        
                        stats_data.append(stats_entry)
                    
                    stats_export_df = pd.DataFrame(stats_data)
                    
                    st.markdown("**Cluster Statistics**")
                    st.dataframe(stats_export_df, use_container_width=True)
                    
                    csv_stats = stats_export_df.to_csv(index=False)
                    st.download_button(
                        label="Download Cluster Statistics (CSV)",
                        data=csv_stats,
                        file_name=f"cluster_statistics_{clustering.run_file_tag(clustering_run, n_clusters, n_actual)}.csv",
                        mime="text/csv"
                    )
                
                with col4:
                    # Export configuration/methodology
                    # From the computed run and the current cut of its hierarchy (not live widget values)
                    config_data = clustering.run_configuration(clustering_run, n_clusters, cluster_labels)
                    
                    config_df = pd.DataFrame([config_data]).T
                    config_df.columns = ['Value']
                    
                    st.markdown("**Analysis Configuration**")
                    st.dataframe(config_df, use_container_width=True)
                    
                    csv_config = config_df.to_csv()
                    st.download_button(
                        label="Download Configuration (CSV)",
                        data=csv_config,
                        file_name=f"analysis_configuration_{clustering.run_file_tag(clustering_run, n_clusters, n_actual)}.csv",
                        mime="text/csv"
                    )
            
            # ===========================
            # TAB 2: ANALYSIS SUMMARY
            # ===========================
            with export_tab2:
                st.markdown("#### Comprehensive Analysis Summary")
                
                # Overall metrics
                st.markdown("### Overall Metrics")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Trajectories", len(st.session_state.trajectory_ids))
                
                with col2:
                    st.metric("Number of Clusters", n_actual)
                
                with col3:
                    avg_cluster_size = len(cluster_labels) / n_actual
                    st.metric("Avg Cluster Size", f"{avg_cluster_size:.1f}")
                
                with col4:
                    if 'trajectories' in st.session_state and st.session_state.trajectories is not None:
                        avg_traj_length = np.mean([len(traj) for traj in st.session_state.trajectories])
                        st.metric("Avg Trajectory Length", f"{avg_traj_length:.1f}")
                    else:
                        st.metric("Avg Trajectory Length", "N/A")
                
                st.markdown("---")
                
                # Cluster distribution
                st.markdown("### Cluster Distribution")
                
                import plotly.express as px
                
                cluster_counts = pd.DataFrame({
                    'Cluster': [f"Cluster {i}" for i in range(1, n_actual + 1)],
                    'Count': [(cluster_labels == i).sum() for i in range(1, n_actual + 1)]
                })
                
                fig_dist = px.bar(
                    cluster_counts,
                    x='Cluster',
                    y='Count',
                    color='Count',
                    color_continuous_scale='Viridis'
                )
                
                fig_dist.update_layout(
                    xaxis_title="Cluster",
                    yaxis_title="Number of Trajectories",
                    height=400
                )
                
                clustering.add_run_header(fig_dist, clustering_run, "Trajectories per cluster", n_clusters, cluster_labels)
                st.plotly_chart(fig_dist, use_container_width=True)
                
                # Pie chart
                fig_pie = px.pie(
                    cluster_counts,
                    values='Count',
                    names='Cluster',
                )
                
                clustering.add_run_header(fig_pie, clustering_run, "Cluster sizes (%)", n_clusters, cluster_labels)
                st.plotly_chart(fig_pie, use_container_width=True)
                
                st.markdown("---")
                
                # Distance matrix statistics
                st.markdown("### Distance Matrix Statistics")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Get upper triangle (excluding diagonal)
                    triu_indices = np.triu_indices_from(st.session_state.distance_matrix, k=1)
                    distances = st.session_state.distance_matrix[triu_indices]
                    
                    st.markdown("**Overall Distance Statistics:**")
                    st.write(f"- **Mean Distance**: {distances.mean():.4f}")
                    st.write(f"- **Median Distance**: {np.median(distances):.4f}")
                    st.write(f"- **Std Deviation**: {distances.std():.4f}")
                    st.write(f"- **Min Distance**: {distances.min():.4f}")
                    st.write(f"- **Max Distance**: {distances.max():.4f}")
                
                with col2:
                    # Distance histogram
                    fig_hist = px.histogram(
                        x=distances,
                        nbins=50,
                        labels={'x': 'Distance', 'y': 'Frequency'}
                    )
                    
                    fig_hist.update_layout(height=300)
                    clustering.add_run_header(fig_hist, clustering_run, "Distribution of pairwise dissimilarities", wrap=55)
                    st.plotly_chart(fig_hist, use_container_width=True)
                
                st.markdown("---")
                
                # Methodology summary
                st.markdown("### Methodology")
                
                st.markdown(f"""
                **Clustering Approach:**
                - **Method**: {clustering.method_label(clustering_run['method'])}
                - **Distance Metric**: {clustering.DISTANCE_METRICS[clustering_run['method']]}
                - **Linkage**: {clustering.LINKAGE_LABELS[clustering_run['linkage']].capitalize()}: {clustering.HELP[clustering_run['linkage']]}
                - **Algorithm**: Hierarchical Agglomerative Clustering
                
                **Process:**
                1. Computed pairwise dissimilarities between all trajectories
                2. Built the hierarchy with {clustering.LINKAGE_LABELS[clustering_run['linkage']]} on the condensed pairwise matrix
                3. Cut that hierarchy into {count_text}
                4. Assigned each trajectory to its cluster
                5. Checked with silhouette analysis (original pairwise dissimilarities) and MDS visualisation
                """)
            
            # ===========================
            # TAB 3: DOCUMENTATION
            # ===========================
            with export_tab3:
                st.markdown("#### User Guide & Documentation")
                
                st.markdown("""
                ## Trajectory Clustering Analysis Tool
                
                ### Overview
                This tool provides comprehensive trajectory clustering analysis using hierarchical methods.
                It supports multiple distance metrics and visualisation techniques to explore spatiotemporal patterns.
                
                ---
                
                ### Workflow Steps
                
                #### **Data Loading & Infrastructure**
                - Load trajectory data from CSV/Excel files
                - Initialise clustering algorithms and distance computation functions
                
                #### **Distance Computation**
                Choose how trajectory dissimilarity is calculated; a compatible linkage is then used:
                - **Feature-based clustering (Euclidean)**, Ward linkage: Euclidean distances between standardised feature vectors
                - **Spatial clustering (Chamfer)**, average linkage: symmetric Chamfer dissimilarity of the occupied locations
                - **Spatiotemporal clustering (DTW)**, average linkage: Dynamic Time Warping on (x, y, tst)
                
                #### **Dendrogram & Clustering**
                - View hierarchical clustering structure
                - Select optimal number of clusters (manual or auto-detect)
                - Assign trajectories to clusters
                
                #### **Analysis Tools**
                - **MDS Visualisation**: Project high-dimensional distances to 2D/3D
                - **Similarity Search**: Find most similar trajectories
                - **Silhouette Analysis**: Validate cluster quality
                
                #### **Cluster Visualisations**
                - 2D spatial plots of clustered trajectories
                - 3D spatiotemporal views
                - Side-by-side cluster comparison
                
                #### **Export & Summary**
                - Download cluster assignments, distance matrices, statistics
                - View comprehensive analysis summary
                - Access this documentation
                
                ---
                
                ### Distance Metrics Explained
                
                **1. Feature-based clustering (Euclidean), Ward linkage**
                - Extracts summary features (e.g. travelled distance, speeds, sinuosity, spatial extent), standardises them
                  and computes Euclidean distances between the feature vectors
                - Suited to comparing overall trajectory characteristics
                - Fast computation
                
                **2. Spatial clustering (Chamfer), average linkage**
                - For every position, the distance to the nearest position of the other trajectory, averaged in both directions
                - Compares the locations occupied; ignores observation order and timing
                - Symmetric dissimilarity
                
                **3. Spatiotemporal clustering (DTW), average linkage**
                - Aligns ordered observations, allowing them to be matched at different positions in their sequences
                - Each aligned pair costs the Euclidean distance between (x, y, tst); tst is unscaled, so one tst step
                  weighs as much as one coordinate unit, and the sum grows with trajectory length
                
                **Why two linkages?** Ward needs Euclidean geometry, which only the feature vectors provide. Chamfer and DTW
                dissimilarities are not Euclidean in general, so average linkage (mean dissimilarity between all pairs across
                two groups) is used for them. Comparing approaches therefore changes both the dissimilarity and the linkage.
                
                ---
                
                ### Interpreting Results
                
                **Dendrogram:**
                - Height indicates dissimilarity when clusters merge
                - Longer vertical lines = more distinct clusters
                - Cut at desired height to get cluster count
                
                **Silhouette Score:**
                - Range: -1 to 1
                - > 0.7: Excellent clustering
                - > 0.5: Good clustering
                - > 0.3: Moderate clustering
                - < 0.3: Poor clustering
                
                **MDS Plot:**
                - Shows relative positions based on distances
                - Closer points = more similar trajectories
                - Colour indicates cluster membership
                
                ---
                
                ### Tips & Best Practices
                
                1. **Choosing Distance Metric:**
                   - Start with Features for quick exploration
                   - Use Spatial if shape matters more than timing
                   - Use DTW when the order of positions matters; note that tst enters its cost directly
                
                2. **Selecting Number of Clusters:**
                   - Use the suggestion as a starting point
                   - Check silhouette scores for validation
                   - Consider domain knowledge
                
                3. **Interpreting Clusters:**
                   - Examine cluster visualisations in Step 6
                   - Use similarity search to find representatives
                   - Check cluster statistics for size balance
                
                4. **Performance:**
                   - Large datasets (>1000 trajectories) may be slow
                   - DTW is most computationally expensive
                   - Features method is fastest
                
                ---
                
                ### Troubleshooting
                
                **Q: Distance matrix computation is slow**
                - Try Features method first (fastest)
                - Reduce number of trajectories with filters
                - Be patient with DTW on large datasets
                
                **Q: Clusters seem arbitrary**
                - Check silhouette scores (should be > 0.3)
                - Try different number of clusters
                - Consider different distance metric
                
                **Q: Visualisations not showing**
                - Ensure you completed distance computation in Step 3
                - Check that cluster assignment was performed in Step 4
                
                **Q: Export buttons not working**
                - Complete all previous steps first
                - Ensure clustering is performed
                
                ---
                
                ### Citation
                
                If you use this tool in your research, please cite:
                
                ```
                Trajectory Clustering Analysis Tool
                Hierarchical Clustering with Multiple Distance Metrics
                [Your Institution/Project Name]
                2025
                ```
                """)
                
                st.markdown("---")
                st.success("Documentation complete! Use the tabs above to export data and view analysis summary.")
            
            st.markdown('---')
            st.success("**Analysis Complete!** All steps finished. Use the tabs above to export results and view summary.")
    
    elif analysis_method == "Extra":
        st.header("Extra Analysis Methods")

        extra_methods = [
            "Heat map animations",
            "PDP",
            "QTC"
        ]

        selected_extra_method = st.selectbox(
            "Select an extra method:",
            extra_methods
        )

        st.markdown('---')

        # Use selections from sidebar
        selected_configs = st.session_state.shared_selected_configs
        selected_objects = st.session_state.shared_selected_objects

        # Time range
        min_time = float(df['tst'].min())
        max_time = float(df['tst'].max())

        init_time_range("extra_start", "extra_end", min_time, max_time)
        col1, col2 = st.columns(2)
        with col1:
            start_time = st.number_input(
                "Start time",
                min_value=min_time,
                max_value=max_time,
                step=0.01,
                format="%.2f",
                key="extra_start"
            )
        with col2:
            end_time = st.number_input(
                "End time",
                min_value=min_time,
                max_value=max_time,
                step=0.01,
                format="%.2f",
                key="extra_end"
            )

        if not time_range_valid(start_time, end_time):
            st.stop()
        st.markdown('---')

        if selected_extra_method == "Heat map animations":
            st.subheader("Heat Map Animations")
            st.info("This method creates animated heat maps showing density patterns over time.")
            
            col1, col2 = st.columns(2)
            with col1:
                grid_resolution = st.slider("Grid resolution", 10, 100, 30, key="heatmap_resolution")
            with col2:
                time_window = st.slider("Time window size", 5, 50, 10, key="heatmap_window")
            
            if st.button("Generate Heat Map Animation", key="run_heatmap_animation"):
                with st.spinner("Generating heat map animation..."):
                    # Get time steps
                    filtered_df = df[
                        (df['config_source'].isin(selected_configs)) &
                        (df['obj'].isin(selected_objects)) &
                        (df['tst'] >= start_time) &
                        (df['tst'] <= end_time)
                    ]
                    
                    # Create grid (data extent when no court is selected)
                    if court_type in ('Tennis', 'Football'):
                        court_dims = get_court_dimensions(court_type)
                        x_edges = np.linspace(0, court_dims['width'], grid_resolution)
                        y_edges = np.linspace(0, court_dims['height'], grid_resolution)
                    else:
                        x_edges = np.linspace(filtered_df['x'].min(), filtered_df['x'].max(), grid_resolution)
                        y_edges = np.linspace(filtered_df['y'].min(), filtered_df['y'].max(), grid_resolution)
                    
                    time_steps = sorted(filtered_df['tst'].unique())
                    
                    if len(time_steps) == 0:
                        st.error("No data in selected time range.")
                    else:
                        # Create frames for animation
                        frames = []
                        
                        for i in range(0, len(time_steps), time_window):
                            window_times = time_steps[i:i+time_window]
                            window_data = filtered_df[filtered_df['tst'].isin(window_times)]
                            
                            # Create 2D histogram
                            heatmap, _, _ = np.histogram2d(
                                window_data['x'],
                                window_data['y'],
                                bins=[x_edges, y_edges]
                            )
                            
                            frames.append(heatmap.T)
                        
                        if len(frames) == 0:
                            st.error("Not enough data to create animation.")
                        else:
                            # Create initial figure
                            fig = create_pitch_figure(court_type)
                            
                            # Add heatmap
                            fig.add_trace(go.Heatmap(
                                z=frames[0],
                                x=x_edges,
                                y=y_edges,
                                colorscale='Hot',
                                opacity=0.6,
                                showscale=True,
                                hovertemplate='x: %{x:.1f}<br>y: %{y:.1f}<br>density: %{z}<extra></extra>'
                            ))
                            
                            # Create animation frames
                            plot_frames = [
                                go.Frame(
                                    data=[go.Heatmap(
                                        z=frame,
                                        x=x_edges,
                                        y=y_edges,
                                        colorscale='Hot',
                                        opacity=0.6,
                                        showscale=True
                                    )],
                                    name=str(idx)
                                )
                                for idx, frame in enumerate(frames)
                            ]
                            
                            fig.frames = plot_frames
                            
                            # Add play button
                            fig.update_layout(
                                updatemenus=[{
                                    'type': 'buttons',
                                    'showactive': False,
                                    'buttons': [
                                        {
                                            'label': '▶ Play',
                                            'method': 'animate',
                                            'args': [None, {
                                                'frame': {'duration': 200, 'redraw': True},
                                                'fromcurrent': True,
                                                'mode': 'immediate'
                                            }]
                                        },
                                        {
                                            'label': 'Pause',
                                            'method': 'animate',
                                            'args': [[None], {
                                                'frame': {'duration': 0, 'redraw': False},
                                                'mode': 'immediate'
                                            }]
                                        }
                                    ],
                                    'x': 0.1,
                                    'y': 1.15
                                }],
                                sliders=[{
                                    'steps': [
                                        {
                                            'args': [[f.name], {
                                                'frame': {'duration': 0, 'redraw': True},
                                                'mode': 'immediate'
                                            }],
                                            'label': f'Frame {i}',
                                            'method': 'animate'
                                        }
                                        for i, f in enumerate(plot_frames)
                                    ],
                                    'x': 0.1,
                                    'len': 0.85,
                                    'y': 0
                                }]
                            )
                            
                            # Determine if we should use container width based on court type
                            use_container_width = (court_type == 'Football')
                            render_interactive_chart(fig, "Animated density heat map", use_container_width=use_container_width)
                            
                            # Static aggregate heatmap
                            st.subheader("Aggregate Heat Map")
                            aggregate_heatmap, _, _ = np.histogram2d(
                                filtered_df['x'],
                                filtered_df['y'],
                                bins=[x_edges, y_edges]
                            )
                            
                            fig_static = create_pitch_figure(court_type)
                            fig_static.add_trace(go.Heatmap(
                                z=aggregate_heatmap.T,
                                x=x_edges,
                                y=y_edges,
                                colorscale='Hot',
                                opacity=0.6,
                                showscale=True,
                                hovertemplate='x: %{x:.1f}<br>y: %{y:.1f}<br>density: %{z}<extra></extra>'
                            ))
                            
                            render_interactive_chart(fig_static, "Overall density across entire time period", use_container_width=use_container_width)
            
        elif selected_extra_method == "PDP":
            st.subheader("PDP (Pairwise Distance Profile)")
            st.info("This method analyses pairwise distances between trajectories over time.")
            
            if st.button("Calculate PDP", key="run_pdp"):
                with st.spinner("Calculating pairwise distance profiles..."):
                    # Get trajectories with time information
                    trajectories = []
                    traj_ids = []
                    
                    for config in selected_configs:
                        for obj_id in selected_objects:
                            obj_data = df[(df['obj'] == obj_id) & 
                                        (df['config_source'] == config) &
                                        (df['tst'] >= start_time) & 
                                        (df['tst'] <= end_time)].sort_values('tst')
                            
                            if len(obj_data) >= 2:
                                trajectories.append(obj_data[['tst', 'x', 'y']].values)
                                traj_ids.append(f"{config}-Obj{obj_id}")
                    
                    if len(trajectories) < 2:
                        st.error("Need at least 2 trajectories for PDP analysis.")
                    else:
                        # Find common time steps
                        all_times = sorted(set().union(*[set(traj[:, 0]) for traj in trajectories]))
                        
                        # Calculate pairwise distances at each time step
                        n_trajs = len(trajectories)
                        pdp_data = {f"{traj_ids[i]} - {traj_ids[j]}": [] 
                                   for i in range(n_trajs) for j in range(i+1, n_trajs)}
                        
                        for t in all_times:
                            positions = {}
                            for idx, traj in enumerate(trajectories):
                                # Find position at time t (or closest)
                                time_diffs = np.abs(traj[:, 0] - t)
                                closest_idx = np.argmin(time_diffs)
                                if time_diffs[closest_idx] < 5:  # Within 5 time units
                                    positions[idx] = traj[closest_idx, 1:3]
                            
                            # Calculate pairwise distances
                            for i in range(n_trajs):
                                for j in range(i+1, n_trajs):
                                    if i in positions and j in positions:
                                        dist = euclidean(positions[i], positions[j])
                                        pdp_data[f"{traj_ids[i]} - {traj_ids[j]}"].append((t, dist))
                        
                        # Plot PDP
                        st.subheader("Pairwise Distance Profile")
                        fig = go.Figure()
                        
                        for pair_name, distances in pdp_data.items():
                            if distances:
                                times, dists = zip(*distances)
                                fig.add_trace(go.Scatter(
                                    x=times,
                                    y=dists,
                                    mode='lines',
                                    name=pair_name
                                ))
                        
                        fig.update_layout(
                            title="Distance Between Trajectory Pairs Over Time",
                            xaxis_title="Time",
                            yaxis_title="Distance (meters)",
                            height=600
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Statistics
                        st.subheader("Distance Statistics")
                        stats_data = []
                        for pair_name, distances in pdp_data.items():
                            if distances:
                                dists = [d[1] for d in distances]
                                stats_data.append({
                                    'Pair': pair_name,
                                    'Mean Distance': np.mean(dists),
                                    'Min Distance': np.min(dists),
                                    'Max Distance': np.max(dists),
                                    'Std Dev': np.std(dists)
                                })
                        
                        if stats_data:
                            st.dataframe(pd.DataFrame(stats_data).round(2))
            
        elif selected_extra_method == "QTC":
            st.subheader("QTC (Qualitative Trajectory Calculus)")
            st.info("This method uses qualitative representations to characterize trajectory relationships.")
            
            if len(selected_objects) < 2:
                st.warning("QTC requires at least 2 objects. Please select more objects.")
            else:
                if st.button("Calculate QTC", key="run_qtc"):
                    with st.spinner("Calculating qualitative trajectory calculus..."):
                        # Get first two trajectories for demonstration
                        traj_data = []
                        traj_ids = []
                        
                        for config in selected_configs[:1]:  # Use first config
                            for obj_id in selected_objects[:2]:  # Use first two objects
                                obj_data = df[(df['obj'] == obj_id) & 
                                            (df['config_source'] == config) &
                                            (df['tst'] >= start_time) & 
                                            (df['tst'] <= end_time)].sort_values('tst')
                                
                                if len(obj_data) >= 2:
                                    traj_data.append(obj_data[['tst', 'x', 'y']].values)
                                    traj_ids.append(f"{config}-Obj{obj_id}")
                        
                        if len(traj_data) < 2:
                            st.error("Need at least 2 valid trajectories.")
                        else:
                            st.info(f"Analysing QTC between {traj_ids[0]} and {traj_ids[1]}")
                            
                            # Find common time steps
                            times1 = set(traj_data[0][:, 0])
                            times2 = set(traj_data[1][:, 0])
                            common_times = sorted(times1 & times2)
                            
                            if len(common_times) < 2:
                                st.error("Trajectories don't overlap in time.")
                            else:
                                # Calculate QTC values
                                qtc_values = []
                                
                                for i in range(len(common_times) - 1):
                                    t1 = common_times[i]
                                    t2 = common_times[i + 1]
                                    
                                    # Get positions at both times
                                    idx1_t1 = np.where(traj_data[0][:, 0] == t1)[0][0]
                                    idx1_t2 = np.where(traj_data[0][:, 0] == t2)[0][0]
                                    idx2_t1 = np.where(traj_data[1][:, 0] == t1)[0][0]
                                    idx2_t2 = np.where(traj_data[1][:, 0] == t2)[0][0]
                                    
                                    pos1_t1 = traj_data[0][idx1_t1, 1:3]
                                    pos1_t2 = traj_data[0][idx1_t2, 1:3]
                                    pos2_t1 = traj_data[1][idx2_t1, 1:3]
                                    pos2_t2 = traj_data[1][idx2_t2, 1:3]
                                    
                                    # Calculate distance at both times
                                    dist_t1 = euclidean(pos1_t1, pos2_t1)
                                    dist_t2 = euclidean(pos1_t2, pos2_t2)
                                    
                                    # QTC Basic: are objects getting closer (-), staying same (0), or moving apart (+)
                                    threshold = 0.5  # meters
                                    if dist_t2 < dist_t1 - threshold:
                                        qtc = "-"  # Getting closer
                                    elif dist_t2 > dist_t1 + threshold:
                                        qtc = "+"  # Moving apart
                                    else:
                                        qtc = "0"  # Stable distance
                                    
                                    qtc_values.append({
                                        'time': t1,
                                        'distance_t1': dist_t1,
                                        'distance_t2': dist_t2,
                                        'qtc': qtc
                                    })
                                
                                # Display QTC sequence
                                st.subheader("QTC Sequence")
                                qtc_sequence = ''.join([v['qtc'] for v in qtc_values])
                                st.code(qtc_sequence)
                                
                                st.write("**Legend:**")
                                st.write("- `-`: Objects getting closer")
                                st.write("- `0`: Distance stable")
                                st.write("- `+`: Objects moving apart")
                                
                                # Plot distance over time
                                st.subheader("Distance Over Time")
                                fig = go.Figure()
                                
                                times = [v['time'] for v in qtc_values]
                                dists = [v['distance_t1'] for v in qtc_values]
                                qtcs = [v['qtc'] for v in qtc_values]
                                
                                # Color points by QTC value
                                colors = ['red' if q == '-' else 'gray' if q == '0' else 'blue' 
                                         for q in qtcs]
                                
                                fig.add_trace(go.Scatter(
                                    x=times,
                                    y=dists,
                                    mode='lines+markers',
                                    marker=dict(color=colors, size=8),
                                    line=dict(color='lightgray'),
                                    name='Distance',
                                    hovertemplate='Time: %{x}<br>Distance: %{y:.2f}m<extra></extra>'
                                ))
                                
                                fig.update_layout(
                                    title=f"Distance between {traj_ids[0]} and {traj_ids[1]}",
                                    xaxis_title="Time",
                                    yaxis_title="Distance (meters)",
                                    height=500
                                )
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # QTC statistics
                                st.subheader("QTC Statistics")
                                qtc_counts = pd.Series(qtcs).value_counts()
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Getting Closer", qtc_counts.get('-', 0))
                                with col2:
                                    st.metric("Stable", qtc_counts.get('0', 0))
                                with col3:
                                    st.metric("Moving Apart", qtc_counts.get('+', 0))
                                
                                # Visualize trajectories
                                st.subheader("Trajectory Visualisation")
                                fig_traj = create_pitch_figure(court_type)
                                
                                for idx, traj_id in enumerate(traj_ids[:2]):
                                    config, obj_part = traj_id.split('-Obj')
                                    obj_id = int(float(obj_part))
                                    
                                    obj_data = df[(df['obj'] == obj_id) & 
                                                (df['config_source'] == config) &
                                                (df['tst'] >= start_time) & 
                                                (df['tst'] <= end_time)].sort_values('tst')
                                    
                                    color = ['blue', 'red'][idx]
                                    fig_traj.add_trace(go.Scatter(
                                        x=obj_data['x'],
                                        y=obj_data['y'],
                                        mode='lines+markers',
                                        name=traj_id,
                                        line=dict(color=color, width=2),
                                        marker=dict(size=4, color=color)
                                    ))
                                
                                # Determine if we should use container width based on court type
                                use_container_width = (court_type == 'Football')
                                render_interactive_chart(fig_traj, "Trajectories analysed with QTC", use_container_width=use_container_width)

# Run the app
if __name__ == "__main__":
    main()
