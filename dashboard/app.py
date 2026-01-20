"""
CLR Dashboard - Streamlit Monitoring Application
Real-time visualization of routing metrics and system performance
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import httpx
from datetime import datetime, timedelta
import time

# Configuration
API_BASE_URL = "http://localhost:8000"
REFRESH_INTERVAL = 5  # seconds

# Page config
st.set_page_config(
    page_title="CLR Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .tier-rule { color: #00d4aa; }
    .tier-small { color: #ffd93d; }
    .tier-big { color: #ff6b6b; }
    .stMetric > div {
        background-color: #1e1e2e;
        padding: 10px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# API Helpers
# =============================================================================

@st.cache_data(ttl=5)
def fetch_metrics():
    """Fetch metrics from API"""
    try:
        response = httpx.get(f"{API_BASE_URL}/metrics", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Failed to fetch metrics: {e}")
        return None


@st.cache_data(ttl=5)
def fetch_health():
    """Fetch health status"""
    try:
        response = httpx.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"status": "unavailable", "error": str(e)}


def submit_query(query: str, force_tier: str = None):
    """Submit a query to the API"""
    try:
        payload = {"query": query}
        if force_tier:
            payload["force_tier"] = force_tier
        response = httpx.post(f"{API_BASE_URL}/query", json=payload, timeout=120)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}


# =============================================================================
# Dashboard Components
# =============================================================================

def render_header():
    """Render dashboard header"""
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.title("🧠 Cognitive Load Router")
        st.caption("Intelligent Query Routing System")
    
    with col2:
        health = fetch_health()
        status_color = "🟢" if health.get("status") == "healthy" else "🟡" if health.get("status") == "degraded" else "🔴"
        st.metric("System Status", f"{status_color} {health.get('status', 'unknown').upper()}")
    
    with col3:
        st.metric("Last Update", datetime.now().strftime("%H:%M:%S"))


def render_key_metrics(metrics):
    """Render key metrics cards"""
    st.subheader("📊 Key Metrics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Total Requests",
            f"{metrics.get('total_requests', 0):,}",
            delta=None
        )
    
    with col2:
        savings = metrics.get('cost_savings', {})
        st.metric(
            "Cost Savings",
            f"{savings.get('savings_percent', 0):.1f}%",
            delta=f"${savings.get('savings', 0):.4f}"
        )
    
    with col3:
        learning = metrics.get('learning_stats', {})
        accuracy = learning.get('routing_accuracy', {}).get('accuracy', 0) * 100
        st.metric(
            "Routing Accuracy",
            f"{accuracy:.1f}%"
        )
    
    with col4:
        sla = metrics.get('sla_compliance', {})
        avg_sla = sum(sla.values()) / max(len(sla), 1) * 100
        st.metric(
            "SLA Compliance",
            f"{avg_sla:.1f}%"
        )
    
    with col5:
        escalation = learning.get('routing_accuracy', {}).get('escalation_rate', 0) * 100
        st.metric(
            "Escalation Rate",
            f"{escalation:.1f}%"
        )


def render_tier_distribution(metrics):
    """Render tier distribution chart"""
    st.subheader("🎯 Routing Distribution")
    
    distribution = metrics.get('tier_distribution', {})
    
    if not distribution or all(v == 0 for v in distribution.values()):
        st.info("No routing data yet. Submit some queries to see distribution.")
        return
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Pie chart
        fig = px.pie(
            values=list(distribution.values()),
            names=list(distribution.keys()),
            color=list(distribution.keys()),
            color_discrete_map={
                'RULE': '#00d4aa',
                'SMALL': '#ffd93d',
                'BIG': '#ff6b6b'
            },
            title="Requests by Tier"
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Bar chart with metrics
        tier_metrics = metrics.get('tier_metrics', {})
        if tier_metrics:
            df = pd.DataFrame([
                {
                    'Tier': tier,
                    'Requests': data.get('request_count', 0),
                    'Success Rate': data.get('success_rate', 0) * 100,
                    'Avg Latency (ms)': data.get('avg_latency_ms', 0)
                }
                for tier, data in tier_metrics.items()
            ])
            
            fig = px.bar(
                df,
                x='Tier',
                y='Requests',
                color='Tier',
                color_discrete_map={
                    'RULE': '#00d4aa',
                    'SMALL': '#ffd93d',
                    'BIG': '#ff6b6b'
                },
                title="Request Count by Tier"
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, use_container_width=True)


def render_latency_metrics(metrics):
    """Render latency metrics"""
    st.subheader("⏱️ Latency Performance")
    
    latency = metrics.get('latency_percentiles', {})
    sla = metrics.get('sla_compliance', {})
    
    if not latency:
        st.info("No latency data yet.")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Latency percentiles bar chart
        data = []
        for tier, percentiles in latency.items():
            for p, value in percentiles.items():
                data.append({
                    'Tier': tier,
                    'Percentile': p.upper(),
                    'Latency (ms)': value
                })
        
        if data:
            df = pd.DataFrame(data)
            fig = px.bar(
                df,
                x='Tier',
                y='Latency (ms)',
                color='Percentile',
                barmode='group',
                title="Latency Percentiles by Tier"
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # SLA compliance gauges
        st.write("**SLA Compliance**")
        for tier, compliance in sla.items():
            st.progress(compliance, text=f"{tier}: {compliance*100:.1f}%")


def render_learning_stats(metrics):
    """Render learning engine statistics"""
    st.subheader("🎓 Learning Engine")
    
    learning = metrics.get('learning_stats', {})
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**Tier Success Rates**")
        success_rates = learning.get('tier_success_rates', {})
        for tier, rate in success_rates.items():
            st.progress(rate, text=f"{tier}: {rate*100:.1f}%")
    
    with col2:
        st.write("**Tier Escalation Rates**")
        esc_rates = learning.get('tier_escalation_rates', {})
        for tier, rate in esc_rates.items():
            color = "normal" if rate < 0.2 else "inverse"
            st.progress(min(rate, 1.0), text=f"{tier}: {rate*100:.1f}%")
    
    with col3:
        st.write("**Training Status**")
        st.metric("Samples Since Retrain", learning.get('samples_since_retrain', 0))
        st.metric("Quality Threshold", f"{learning.get('quality_threshold', 0.6):.2f}")
        last_retrain = learning.get('last_retrain_time')
        if last_retrain:
            st.caption(f"Last retrain: {last_retrain}")


def render_query_tester():
    """Render interactive query tester"""
    st.subheader("🧪 Query Tester")
    
    with st.form("query_form"):
        query = st.text_area(
            "Enter a query to test routing:",
            placeholder="e.g., 'What is machine learning?' or 'Hello!'"
        )
        
        col1, col2 = st.columns([3, 1])
        with col1:
            submitted = st.form_submit_button("🚀 Submit Query", use_container_width=True)
        with col2:
            force_tier = st.selectbox("Force Tier", ["Auto", "RULE", "SMALL", "BIG"])
    
    if submitted and query:
        with st.spinner("Processing query..."):
            tier = None if force_tier == "Auto" else force_tier
            result = submit_query(query, tier)
        
        if "error" in result:
            st.error(f"Error: {result['error']}")
        else:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.success("Query processed successfully!")
                st.write("**Response:**")
                st.write(result.get('response', 'No response'))
            
            with col2:
                tier_colors = {'RULE': '🟢', 'SMALL': '🟡', 'BIG': '🔴'}
                tier_used = result.get('tier_used', 'UNKNOWN')
                st.metric("Tier Used", f"{tier_colors.get(tier_used, '⚪')} {tier_used}")
                st.metric("Latency", f"{result.get('latency_ms', 0)} ms")
                st.metric("Confidence", f"{result.get('confidence', 0)*100:.1f}%")
                
                if result.get('quality_score'):
                    st.metric("Quality", f"{result.get('quality_score')*100:.1f}%")
                
                if result.get('escalated'):
                    st.warning("⬆️ Query was escalated")
                if result.get('cache_hit'):
                    st.info("📦 Cache hit")


def render_sidebar():
    """Render sidebar controls"""
    st.sidebar.header("⚙️ Controls")
    
    # Auto-refresh toggle
    auto_refresh = st.sidebar.checkbox("Auto-refresh", value=True)
    
    if auto_refresh:
        refresh_rate = st.sidebar.slider("Refresh interval (s)", 1, 30, 5)
        st.sidebar.caption(f"Refreshing every {refresh_rate}s")
        time.sleep(0.1)  # Small delay
        st.rerun()
    
    st.sidebar.divider()
    
    # Health status
    st.sidebar.header("🏥 System Health")
    health = fetch_health()
    
    st.sidebar.write(f"**Ollama:** {'✅' if health.get('ollama_available') else '❌'}")
    st.sidebar.write(f"**Database:** {'✅' if health.get('database_connected') else '❌'}")
    st.sidebar.write(f"**Redis:** {'✅' if health.get('redis_connected') else '❌'}")
    
    st.sidebar.divider()
    
    # Quick links
    st.sidebar.header("🔗 Quick Links")
    st.sidebar.markdown(f"[API Docs]({API_BASE_URL}/docs)")
    st.sidebar.markdown(f"[Health Check]({API_BASE_URL}/health)")


# =============================================================================
# Main App
# =============================================================================

def main():
    """Main dashboard application"""
    render_sidebar()
    render_header()
    
    st.divider()
    
    # Fetch metrics
    metrics = fetch_metrics()
    
    if metrics:
        render_key_metrics(metrics)
        
        st.divider()
        
        # Two column layout for charts
        render_tier_distribution(metrics)
        
        st.divider()
        
        render_latency_metrics(metrics)
        
        st.divider()
        
        render_learning_stats(metrics)
    else:
        st.warning("Unable to fetch metrics. Is the API running?")
        st.code(f"Expected API at: {API_BASE_URL}")
    
    st.divider()
    
    render_query_tester()
    
    st.divider()
    
    # Footer
    st.caption("Cognitive Load Router v1.0.0 | Built with ❤️ using Streamlit & FastAPI")


if __name__ == "__main__":
    main()
