-- ============================================================
-- database/schema.sql
-- Smart Student Attendance & Campus Tracking System
-- Run once to initialise the MySQL database.
-- Usage:  mysql -u root -p < database/schema.sql
-- ============================================================

CREATE DATABASE IF NOT EXISTS smart_attendance_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE smart_attendance_db;

-- ────────────────────────────────────────────────────────────
-- admins
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS admins (
  id            INT AUTO_INCREMENT PRIMARY KEY,
  username      VARCHAR(50)  NOT NULL UNIQUE,
  email         VARCHAR(120) NOT NULL UNIQUE,
  password_hash VARCHAR(256) NOT NULL,
  full_name     VARCHAR(100) NOT NULL,
  role          VARCHAR(20)  NOT NULL DEFAULT 'admin',
  is_active     TINYINT(1)   NOT NULL DEFAULT 1,
  created_at    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_login    DATETIME,
  INDEX idx_admins_username (username)
) ENGINE=InnoDB;

-- Default admin: password = Admin@123
INSERT IGNORE INTO admins (username, email, password_hash, full_name, role)
VALUES (
  'admin',
  'admin@rtu.ac.in',
  '$2b$12$EIXPlaceholderHashReplaceByPythonScript',
  'System Administrator',
  'superadmin'
);

-- ────────────────────────────────────────────────────────────
-- students
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS students (
  id            INT AUTO_INCREMENT PRIMARY KEY,
  rtu_roll_no   VARCHAR(20)  NOT NULL UNIQUE,
  full_name     VARCHAR(100) NOT NULL,
  email         VARCHAR(120) NOT NULL UNIQUE,
  phone         VARCHAR(15),
  branch        VARCHAR(50)  NOT NULL,
  semester      TINYINT      NOT NULL,
  section       VARCHAR(5)   NOT NULL DEFAULT 'A',
  profile_image VARCHAR(255),
  is_active     TINYINT(1)   NOT NULL DEFAULT 1,
  registered_at DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_students_roll (rtu_roll_no),
  INDEX idx_students_branch_sem (branch, semester)
) ENGINE=InnoDB;

-- ────────────────────────────────────────────────────────────
-- face_embeddings
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS face_embeddings (
  id          INT AUTO_INCREMENT PRIMARY KEY,
  student_id  INT          NOT NULL,
  embedding   LONGTEXT     NOT NULL,   -- JSON array of floats
  image_path  VARCHAR(255),
  model_name  VARCHAR(50)  NOT NULL DEFAULT 'VGG-Face',
  created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  is_primary  TINYINT(1)   NOT NULL DEFAULT 0,
  FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
  INDEX idx_fe_student (student_id)
) ENGINE=InnoDB;

-- ────────────────────────────────────────────────────────────
-- camera_locations
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS camera_locations (
  id         INT AUTO_INCREMENT PRIMARY KEY,
  camera_id  VARCHAR(20)  NOT NULL UNIQUE,
  name       VARCHAR(100) NOT NULL,
  location   VARCHAR(200) NOT NULL,
  floor      VARCHAR(20),
  building   VARCHAR(100),
  stream_url VARCHAR(300),            -- 0/1/2 for webcam or rtsp://...
  is_active  TINYINT(1)   NOT NULL DEFAULT 1,
  added_at   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_cam_id (camera_id)
) ENGINE=InnoDB;

INSERT IGNORE INTO camera_locations (camera_id, name, location, floor, building, stream_url)
VALUES
  ('CAM_001', 'Main Gate',     'Main Entrance',    'Ground', 'Admin Block',  '0'),
  ('CAM_002', 'Library Entry', 'Library Building', 'Ground', 'Library',      '1'),
  ('CAM_003', 'CS Lab',        'Computer Lab 1',   '1st',    'Tech Block',   '2');

-- ────────────────────────────────────────────────────────────
-- attendance_logs
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS attendance_logs (
  id               INT AUTO_INCREMENT PRIMARY KEY,
  student_id       INT         NOT NULL,
  date             DATE        NOT NULL,
  status           VARCHAR(10) NOT NULL DEFAULT 'absent',
  first_seen       TIME,
  last_seen        TIME,
  camera_id        VARCHAR(20),
  total_detections INT         NOT NULL DEFAULT 0,
  marked_at        DATETIME,
  notes            VARCHAR(255),
  FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
  UNIQUE KEY uq_student_date (student_id, date),
  INDEX idx_al_date (date),
  INDEX idx_al_student (student_id)
) ENGINE=InnoDB;

-- ────────────────────────────────────────────────────────────
-- movement_logs
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS movement_logs (
  id            INT AUTO_INCREMENT PRIMARY KEY,
  student_id    INT          NOT NULL,
  camera_id     VARCHAR(20)  NOT NULL,
  timestamp     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  confidence    FLOAT,
  snapshot_path VARCHAR(255),
  FOREIGN KEY (student_id) REFERENCES students(id)          ON DELETE CASCADE,
  FOREIGN KEY (camera_id)  REFERENCES camera_locations(camera_id) ON DELETE CASCADE,
  INDEX idx_ml_student   (student_id),
  INDEX idx_ml_camera    (camera_id),
  INDEX idx_ml_timestamp (timestamp)
) ENGINE=InnoDB;

-- ────────────────────────────────────────────────────────────
-- Useful views
-- ────────────────────────────────────────────────────────────

-- Today's attendance summary
CREATE OR REPLACE VIEW v_today_attendance AS
SELECT
  s.rtu_roll_no,
  s.full_name,
  s.branch,
  s.semester,
  COALESCE(a.status, 'absent')   AS status,
  a.first_seen,
  a.last_seen,
  a.camera_id,
  a.total_detections
FROM students s
LEFT JOIN attendance_logs a
  ON a.student_id = s.id AND a.date = CURDATE()
WHERE s.is_active = 1;

-- Student movement timeline
CREATE OR REPLACE VIEW v_movement_timeline AS
SELECT
  m.timestamp,
  s.rtu_roll_no,
  s.full_name,
  c.camera_id,
  c.name        AS camera_name,
  c.location,
  c.building,
  c.floor,
  m.confidence,
  m.snapshot_path
FROM movement_logs m
JOIN students          s ON s.id       = m.student_id
JOIN camera_locations  c ON c.camera_id = m.camera_id
ORDER BY m.timestamp DESC;
