-- CLR Database Initialization Script
-- This runs automatically when the PostgreSQL container first starts

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create enum types
CREATE TYPE tier_type AS ENUM ('RULE', 'SMALL', 'BIG');
CREATE TYPE query_status AS ENUM ('PENDING', 'PROCESSING', 'COMPLETED', 'FAILED');

-- Queries table: logs all incoming queries
CREATE TABLE IF NOT EXISTS queries (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    text TEXT NOT NULL,
    embedding BYTEA,  -- Serialized numpy array
    token_count INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    status query_status DEFAULT 'PENDING'
);

-- Routing decisions table: tracks routing logic
CREATE TABLE IF NOT EXISTS routing_decisions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    query_id UUID REFERENCES queries(id) ON DELETE CASCADE,
    predicted_tier tier_type NOT NULL,
    actual_tier tier_type,
    confidence FLOAT NOT NULL,
    features JSONB,  -- Extracted features as JSON
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Responses table: stores LLM outputs
CREATE TABLE IF NOT EXISTS responses (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    query_id UUID REFERENCES queries(id) ON DELETE CASCADE,
    tier tier_type NOT NULL,
    content TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    quality_score FLOAT,  -- 0.0 to 1.0
    escalated BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Metrics table: detailed performance metrics
CREATE TABLE IF NOT EXISTS metrics (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    query_id UUID REFERENCES queries(id) ON DELETE CASCADE,
    tier tier_type NOT NULL,
    latency_ms INTEGER NOT NULL,
    cost_estimate FLOAT,
    success BOOLEAN NOT NULL,
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Training samples table: labeled data for classifier
CREATE TABLE IF NOT EXISTS training_samples (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    query_text TEXT NOT NULL,
    features JSONB NOT NULL,
    label tier_type NOT NULL,
    source VARCHAR(50),  -- 'manual', 'auto', 'synthetic', 'public_dataset'
    confidence FLOAT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    used_in_training BOOLEAN DEFAULT FALSE
);

-- Indexes for common queries
CREATE INDEX idx_queries_created_at ON queries(created_at DESC);
CREATE INDEX idx_queries_status ON queries(status);
CREATE INDEX idx_routing_decisions_query_id ON routing_decisions(query_id);
CREATE INDEX idx_routing_decisions_predicted_tier ON routing_decisions(predicted_tier);
CREATE INDEX idx_responses_query_id ON responses(query_id);
CREATE INDEX idx_responses_tier ON responses(tier);
CREATE INDEX idx_metrics_tier ON metrics(tier);
CREATE INDEX idx_metrics_created_at ON metrics(created_at DESC);
CREATE INDEX idx_training_samples_label ON training_samples(label);
CREATE INDEX idx_training_samples_used ON training_samples(used_in_training);

-- Function to auto-update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- View for routing statistics
CREATE OR REPLACE VIEW routing_stats AS
SELECT 
    DATE_TRUNC('hour', rd.created_at) as hour,
    rd.predicted_tier,
    rd.actual_tier,
    COUNT(*) as count,
    AVG(rd.confidence) as avg_confidence,
    AVG(r.quality_score) as avg_quality,
    AVG(r.latency_ms) as avg_latency
FROM routing_decisions rd
LEFT JOIN responses r ON rd.query_id = r.query_id
GROUP BY DATE_TRUNC('hour', rd.created_at), rd.predicted_tier, rd.actual_tier
ORDER BY hour DESC;

-- View for tier performance comparison
CREATE OR REPLACE VIEW tier_performance AS
SELECT 
    tier,
    COUNT(*) as total_requests,
    AVG(latency_ms) as avg_latency,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms) as p50_latency,
    PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY latency_ms) as p90_latency,
    PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) as p99_latency,
    AVG(quality_score) as avg_quality,
    SUM(CASE WHEN escalated THEN 1 ELSE 0 END)::FLOAT / COUNT(*) as escalation_rate
FROM responses
WHERE created_at > NOW() - INTERVAL '24 hours'
GROUP BY tier;

COMMENT ON TABLE queries IS 'All incoming user queries with embeddings';
COMMENT ON TABLE routing_decisions IS 'Routing decisions made by the classifier';
COMMENT ON TABLE responses IS 'LLM responses with quality metrics';
COMMENT ON TABLE metrics IS 'Performance and cost metrics per request';
COMMENT ON TABLE training_samples IS 'Labeled samples for difficulty classifier training';
