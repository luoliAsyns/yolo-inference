-- pgvector extension must be enabled first:
-- CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS image_features (
    id SERIAL PRIMARY KEY,
    image_path TEXT NOT NULL,
    embedding vector(768),
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- HNSW index for fast approximate nearest neighbor search with cosine distance
CREATE INDEX IF NOT EXISTS idx_image_features_embedding
    ON image_features USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 200);

-- Auto-update updated_at on row modification
CREATE OR REPLACE FUNCTION update_modified_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER trg_image_features_updated
    BEFORE UPDATE ON image_features
    FOR EACH ROW
    EXECUTE FUNCTION update_modified_column();
