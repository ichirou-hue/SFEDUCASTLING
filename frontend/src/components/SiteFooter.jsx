// Сквозной футер сайта - внутри скролл-контейнера каждой страницы,
// поэтому всегда внизу контента, а не зафиксированной полосой.
import { FOOTER_LEGAL_DOCS } from "../legalDocs.js";

export default function SiteFooter() {
  return (
    <footer className="site-footer">
      <span className="site-footer-brand">GIGACHESS обучение шахматам</span>
      <nav className="site-footer-docs" aria-label="Правовые документы">
        {FOOTER_LEGAL_DOCS.map((doc) => (
          <a
            key={doc.href}
            className="site-footer-link"
            href={doc.href}
            target="_blank"
            rel="noopener noreferrer"
          >
            {doc.label}
          </a>
        ))}
        <a href="/privacy" className="site-footer-link">Аккаунт и данные</a>
      </nav>
      <details className="site-footer-mobile-docs">
        <summary>Документы</summary>
        <nav aria-label="Правовые документы">
          {FOOTER_LEGAL_DOCS.map((doc) => (
            <a key={doc.href} href={doc.href} target="_blank" rel="noopener noreferrer">
              {doc.label}
            </a>
          ))}
          <a href="/privacy">Аккаунт и данные</a>
        </nav>
      </details>
    </footer>
  );
}
