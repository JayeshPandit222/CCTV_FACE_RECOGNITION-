// main.js — RTU Smart Attendance System
// Auto-dismisses flash alerts after 4 seconds
document.addEventListener("DOMContentLoaded", function () {
  setTimeout(function () {
    document.querySelectorAll(".alert").forEach(function (el) {
      el.style.transition = "opacity 0.5s";
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 500);
    });
  }, 4000);

  // Theme Toggle Logic
  const themeToggle = document.getElementById("theme-toggle");
  const themeToggleIcon = document.getElementById("theme-toggle-icon");

  if (themeToggle && themeToggleIcon) {
    // Set initial icon based on active theme
    if (document.documentElement.classList.contains("light-mode")) {
      themeToggleIcon.textContent = "🌙";
    } else {
      themeToggleIcon.textContent = "☀";
    }

    themeToggle.addEventListener("click", function () {
      if (document.documentElement.classList.contains("light-mode")) {
        document.documentElement.classList.remove("light-mode");
        localStorage.setItem("theme", "dark");
        themeToggleIcon.textContent = "☀";
      } else {
        document.documentElement.classList.add("light-mode");
        localStorage.setItem("theme", "light");
        themeToggleIcon.textContent = "🌙";
      }
    });
  }
});
