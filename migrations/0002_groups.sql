-- One link for many people: they all get the same questions, and the person who made it may watch.
CREATE TABLE circle (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    uuid NOT NULL REFERENCES person ON DELETE CASCADE,
    title       text NOT NULL,
    host        text NOT NULL,                -- the name that the candidates read
    track       text NOT NULL,
    interviewer text NOT NULL,
    plan        jsonb NOT NULL,               -- the same questions for everybody
    code        text NOT NULL UNIQUE,         -- the end of the link; it lets people in and shows them nothing
    open        boolean NOT NULL DEFAULT true,
    sample      boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX circle_owner ON circle (owner_id, created_at DESC);

-- The interview still belongs to the candidate, who can delete it.
ALTER TABLE interview
    ADD circle_id uuid REFERENCES circle ON DELETE SET NULL,
    ADD candidate text NOT NULL DEFAULT '';
CREATE INDEX interview_circle ON interview (circle_id, created_at) WHERE circle_id IS NOT NULL;

-- A ticket opens a room, or the place from which a group is watched.
ALTER TABLE ticket
    ALTER interview_id DROP NOT NULL,
    ADD circle_id uuid REFERENCES circle ON DELETE CASCADE,
    ADD CHECK (num_nonnulls(interview_id, circle_id) = 1);
