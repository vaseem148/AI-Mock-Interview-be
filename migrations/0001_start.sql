CREATE TABLE person (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name          text NOT NULL DEFAULT '',
    email         text,
    password_hash text,                       -- without one it is a guest
    settings      jsonb NOT NULL DEFAULT '{}',
    created_at    timestamptz NOT NULL DEFAULT now(),
    expires_at    timestamptz                 -- guests are forgotten after a few days
);
CREATE UNIQUE INDEX person_email ON person (lower(email));
CREATE INDEX person_expires ON person (expires_at) WHERE expires_at IS NOT NULL;

CREATE TABLE session (
    token_hash text PRIMARY KEY,
    person_id  uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    expires_at timestamptz NOT NULL
);
CREATE INDEX session_person ON session (person_id);

-- A curriculum vitae or a job advertisement, and the questions that came out of it.
CREATE TABLE paper (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id  uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    kind       text NOT NULL CHECK (kind IN ('cv', 'job')),
    title      text NOT NULL,
    body       text NOT NULL,
    questions  jsonb NOT NULL DEFAULT '[]',
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX paper_person ON paper (person_id);

CREATE TABLE own_question (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id  uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    question   jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX own_question_person ON own_question (person_id);

CREATE TABLE interview (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id   uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    kind        text NOT NULL DEFAULT 'interview' CHECK (kind IN ('interview', 'taster', 'single', 'retake')),
    track       text NOT NULL,
    title       text NOT NULL,
    interviewer text NOT NULL,
    coach       boolean NOT NULL DEFAULT false,
    plan        jsonb NOT NULL,               -- the questions in their order
    status      text NOT NULL DEFAULT 'ready' CHECK (status IN ('ready', 'running', 'done')),
    summary     jsonb,
    spot_id     uuid,                         -- a retake belongs to a weak spot
    sample      boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now(),
    ended_at    timestamptz
);
CREATE INDEX interview_person ON interview (person_id, created_at DESC);

CREATE TABLE audio (
    id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    seconds   real NOT NULL,
    data      bytea NOT NULL
);
ALTER TABLE audio ALTER COLUMN data SET STORAGE EXTERNAL;   -- MP3 does not get smaller, and ranges stay cheap
CREATE INDEX audio_person ON audio (person_id);

-- One question of an interview with everything that was said about it. `turns` holds the first answer and
-- the answers to second questions: [{ask, words, measures, audio, typed}].
CREATE TABLE answer (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    interview_id uuid NOT NULL REFERENCES interview ON DELETE CASCADE,
    no           int NOT NULL,
    question     jsonb NOT NULL,
    turns        jsonb NOT NULL,
    points       jsonb NOT NULL,
    findings     jsonb NOT NULL,
    measures     jsonb NOT NULL,
    score        jsonb NOT NULL,
    note         jsonb,                       -- what Claude adds: a remark and the answer in better words
    UNIQUE (interview_id, no)
);

CREATE TABLE spot (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id  uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    answer_id  uuid NOT NULL REFERENCES answer ON DELETE CASCADE,
    kind       text NOT NULL,
    title      text NOT NULL,
    detail     text NOT NULL,
    points     jsonb NOT NULL DEFAULT '[]',
    step       int NOT NULL DEFAULT 0,        -- good retakes in a row
    due_at     timestamptz NOT NULL DEFAULT now(),
    closed_at  timestamptz,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX spot_person ON spot (person_id, due_at) WHERE closed_at IS NULL;
ALTER TABLE interview ADD FOREIGN KEY (spot_id) REFERENCES spot ON DELETE CASCADE;

CREATE TABLE story (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id  uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    title      text NOT NULL,
    situation  text NOT NULL DEFAULT '',
    task       text NOT NULL DEFAULT '',
    action     text NOT NULL DEFAULT '',
    result     text NOT NULL DEFAULT '',
    skills     jsonb NOT NULL DEFAULT '[]',
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX story_person ON story (person_id);

CREATE TABLE share (
    token_hash   text PRIMARY KEY,
    interview_id uuid NOT NULL UNIQUE REFERENCES interview ON DELETE CASCADE,
    created_at   timestamptz NOT NULL DEFAULT now(),
    expires_at   timestamptz NOT NULL
);

CREATE TABLE comment (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    answer_id  uuid NOT NULL REFERENCES answer ON DELETE CASCADE,
    turn       int NOT NULL,
    at         real NOT NULL,                 -- seconds in the recording
    author     text NOT NULL,
    body       text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX comment_answer ON comment (answer_id);

-- Opens the door of the room once, within a minute.
CREATE TABLE ticket (
    token_hash   text PRIMARY KEY,
    interview_id uuid NOT NULL REFERENCES interview ON DELETE CASCADE,
    expires_at   timestamptz NOT NULL
);
