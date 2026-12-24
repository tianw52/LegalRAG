import { statutesOf } from "./cases.js";

const REPLACED = {
  "Unemployment Insurance Act|federal": ["Employment Insurance Act", 1996],
  "Immigration Act|federal": ["Immigration and Refugee Protection Act", 2002],
  "Narcotic Control Act|federal": ["Controlled Drugs and Substances Act", 1997],
  "Young Offenders Act|federal": ["Youth Criminal Justice Act", 2003],
  "Juvenile Delinquents Act|federal": ["Young Offenders Act, and later the Youth Criminal Justice Act", 1984],
  "Combines Investigation Act|federal": ["Competition Act", 1986],
  "Canadian Citizenship Act|federal": ["Citizenship Act", 1977],
  "Bankruptcy Act|federal": ["Bankruptcy and Insolvency Act", 1992],
  "Public Service Labour Relations Act|federal": ["Federal Public Sector Labour Relations Act", 2017],
  "Family Relations Act|BC": ["Family Law Act", 2013],
  "Company Act|BC": ["Business Corporations Act", 2004],
  "Condominium Act|BC": ["Strata Property Act", 2000],
  "Human Rights Act|BC": ["Human Rights Code", 1997],
  "Labour Code|BC": ["Industrial Relations Act, and later the Labour Relations Code", 1987],
  "Child and Family Services Act|ON": ["Child, Youth and Family Services Act, 2017", 2018],
  "Police Services Act|ON": ["Community Safety and Policing Act, 2019", 2024],
  "Family Law Reform Act|ON": ["Family Law Act", 1986],
  "Fair Trading Act|AB": ["Consumer Protection Act", 2017],
  "School Act|AB": ["Education Act", 2019],
  "Freedom of Information and Protection of Privacy Act|AB": ["Access to Information Act and the Protection of Privacy Act", 2025],
  "Highway Traffic Act|SK": ["Traffic Safety Act", 2006],
  "Rural Municipality Act|SK": ["Municipalities Act", 2006],
  "Summary Convictions Act|MB": ["Provincial Offences Act", 2017],
};

const GRACE = 5;

export function oldLawOf(c) {
  const main = statutesOf(c)[0]?.key;
  const found = REPLACED[main];
  if (!found || !c.year || c.year > found[1] + GRACE) return null;
  return { name: main.split("|")[0], now: found[0], since: found[1] };
}
