// Юридические документы сайта. PDF лежат в frontend/public/documents
// и раздаются по абсолютным путям как в dev-сервере, так и в production.
// Заменяемые через админку документы отдаются публичным API:
// активный загруженный PDF или встроенный файл из frontend/public/documents.
export const LEGAL_DOCS = {
  privacy: {
    href: "/api/legal-documents/privacy",
    label: "Политика конфиденциальности",
  },
  consent: {
    href: "/api/legal-documents/consent",
    label: "Согласие на обработку персональных данных",
  },
  terms: {
    href: "/api/legal-documents/terms",
    label: "Условия использования",
  },
  processors: {
    href: "/documents/04_Prilozhenie_3_Obrabotchiki_PD.pdf",
    label: "Приложение № 3. Обработчики персональных данных",
  },
  browserStorage: {
    href: "/documents/05_Prilozhenie_4_Khranilische_brauzera.pdf",
    label: "Приложение № 4. Данные в хранилище браузера",
  },
  informationSecurity: {
    href: "/documents/06_Politika_informatsionnoy_bezopasnosti.pdf",
    label: "Политика информационной безопасности",
  },
};

// В футере показываем только ключевые документы, с которыми
// пользователь соглашается при регистрации.
export const FOOTER_LEGAL_DOCS = [
  LEGAL_DOCS.terms,
  LEGAL_DOCS.privacy,
  LEGAL_DOCS.consent,
];
