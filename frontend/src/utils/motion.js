// Photos fade in when they arrive instead of popping in.
export const fadeInPhoto = (e) => {
  e.currentTarget.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 320, easing: "ease-out" });
};

// Plays the closing animation (.is-closing in motion.css), then runs `done` to remove the element.
export const closeSmoothly = (selector, done) => {
  const element = document.querySelector(selector);
  if (!element) return done();
  element.classList.add("is-closing");
  setTimeout(done, 170);
};
