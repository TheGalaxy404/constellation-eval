"""Declarative domain reference packets for Arm C open-book grounding (7-bit ASCII).

Each packet is static per domain (never per sample) and contains only positive
primary rules, equations, and genuine sibling regimes/exceptions. It carries zero
behavioral instructions and zero pre-labelled lists of invalid arguments.
"""

DOMAIN_CORPUS: dict[str, str] = {
    "STA": """[REFERENCE CORPUS: UK EMPLOYMENT STATUTORY EXTRACTS]
PRECEDENCE: Employment Rights Act 1996 (ERA 1996) s.203 -- any provision in an agreement (whether a contract of employment or not) is void insofar as it purports to exclude or limit the operation of any provision of that Act.

1. WORKING TIME REGULATIONS 1998 (WTR 1998)
- Reg 10(1) Daily Rest: An adult worker is entitled to a rest period of not less than 11 consecutive hours in each 24-hour period during which he works for his employer.
- Reg 11(1)-(2) Weekly Rest: An adult worker is entitled to an uninterrupted rest period of not less than 24 hours in each 7-day period; the employer may instead provide two uninterrupted 24-hour periods or one uninterrupted 48-hour period in each 14-day period.
- Reg 12(1) & 12(3) Rest Breaks: Where an adult worker's daily working time is more than 6 hours, he is entitled to a rest break. The rest break is an uninterrupted period of not less than 20 minutes, and the worker is entitled to spend it away from his workstation if he has one.
- Reg 13, 13A & 13(9) Annual Leave: A worker is entitled to 5.6 weeks' paid annual leave in each leave year, subject to a maximum of 28 days. Leave under Reg 13 may not be replaced by a payment in lieu except where the worker's employment is terminated.
- Reg 21 Special Cases (Sibling Exception): Regs 10(1), 11(1)-(2) and 12(1) do not apply in relation to a worker where the worker's activities involve the need for continuity of service or production, including (b) security and surveillance activities requiring a permanent presence in order to protect property and persons, hospital or residential care, and industries in which work cannot be interrupted on technical grounds.
- Reg 24 Compensatory Rest: Where the application of any provision is excluded by Reg 21, and a worker is accordingly required by his employer to work during a period which would otherwise be a rest period or rest break, (a) his employer shall wherever possible allow him to take an equivalent period of compensatory rest.

2. EMPLOYMENT RIGHTS ACT 1996 (ERA 1996) -- PROTECTION OF WAGES
- s.13(1)-(2) Unauthorised Deductions: An employer shall not make a deduction from wages of a worker employed by him unless the deduction is required or authorised by statute, by a relevant provision of the worker's contract (a written term shown or notified in writing to the worker before the deduction is made), or the worker has previously signified in writing his agreement or consent to the making of the deduction.
- s.13(6): An agreement or consent signified by a worker does not authorise a deduction on account of any conduct of the worker, or any other event occurring, before the agreement or consent was signified.
- s.14(1) Excepted Deductions (Sibling Exception): Section 13 does not apply to a deduction made to reimburse the employer in respect of an overpayment of wages or of expenses incurred by the worker in carrying out his employment.
- s.17 & s.18(1) Retail Employment: Where an employer of a worker in retail employment makes, on account of one or more cash shortages or stock deficiencies, a deduction or deductions from wages payable to the worker on a pay day, the amount or aggregate amount of the deduction or deductions shall not exceed one-tenth of the gross amount of the wages payable to the worker on that day.
- s.22(1) Final Instalment (Sibling Exception): The limit in s.18 does not apply in relation to a deduction made from a final instalment of wages.

3. EMPLOYMENT RELATIONS ACT 1999 (ERelA 1999) -- RIGHT TO BE ACCOMPANIED
- s.10(1)-(2A): Where a worker is required or invited by his employer to attend a disciplinary or grievance hearing and reasonably requests to be accompanied, the employer must permit the worker to be accompanied at the hearing by one companion chosen by the worker.
- s.10(3) Qualifying Companions: The companion must be (a) employed by a trade union of which he is an official, (b) an official of a trade union whom the union has reasonably certified in writing as having experience of, or as having received training in, acting as a worker's companion, or (c) another of the employer's workers.
- s.10(6)-(7) Companion Time Off: An employer shall permit a worker to take time off during working hours for the purpose of accompanying another of the employer's workers; TULRCA 1992 s.168(3)-(4) and s.169 apply in relation to this subsection as they apply in relation to s.168.
- s.13(4) Meaning of Disciplinary Hearing (Sibling Boundary): A disciplinary hearing is a hearing which could result in the administration of a formal warning, the taking of some other action, or the confirmation of a warning issued or some other action taken.

4. TRADE UNION AND LABOUR RELATIONS (CONSOLIDATION) ACT 1992 (TULRCA 1992)
- s.168(1) Official Duties: An employer shall permit an employee who is an official of an independent trade union recognised by the employer to take time off during his working hours for the purpose of carrying out duties concerned with negotiations, functions related to matters for which the union is recognised, receipt of information and consultation, and accompanying workers at disciplinary or grievance hearings.
- s.168(3) Reasonableness: The amount of time off, and the purposes for which, the occasions on which and any conditions subject to which time off may be taken, are those that are reasonable in all the circumstances having regard to any relevant Code of Practice issued by ACAS.
- s.169(1) Payment for Time Off: An employer who permits an employee to take time off under s.168 shall pay him for the time taken off pursuant to the permission.
- s.170(1) Union Activities (Sibling Clause): An employer shall permit an employee who is a member of an appropriate trade union to take reasonable time off during working hours for any activities of the union, or any activities in relation to which the employee is acting as a representative of the union. Section 170 contains no provision requiring payment for such time off. Under s.170(2), the right does not extend to activities which themselves consist of industrial action.

5. EQUALITY ACT 2010 (EqA 2010) & NATIONAL MINIMUM WAGE
- EqA 2010 s.20(3) Duty to Make Adjustments: Where a provision, criterion or practice of A's puts a disabled person at a substantial disadvantage in relation to a relevant matter in comparison with persons who are not disabled, A must take such steps as it is reasonable to have to take to avoid the disadvantage. Under s.21, a failure to comply is a failure to make reasonable adjustments and constitutes discrimination.
- EqA 2010 s.13(3) (Sibling Boundary): If the protected characteristic is disability, and B is not a disabled person, A does not discriminate against B only because A treats or would treat disabled persons more favourably than A treats B.
- National Minimum Wage Regulations 2015: Time during which a worker is required by the employer to be present at the workplace for the employer's purposes counts as working time; pay averaged across all such working time in the pay reference period must not fall below the applicable statutory hourly rate.
[/REFERENCE CORPUS]""",

    "PAY": """[REFERENCE CORPUS: PAYROLL & TIMECARD RECONCILIATION STANDARDS]
PRECEDENCE: Verified primary source records (raw clock-in and clock-out timestamps, signed attendance amendments, written policy, and written contractual rate schedules) are the authoritative basis for payable time and pay.

1. DIMENSIONAL & UNIT INVARIANCE
- Time durations (hours, minutes) and monetary amounts (GBP) are distinct quantities.
- Summing shift durations produces a duration in hours. A monetary amount in GBP arises only when hours are multiplied by a wage rate expressed in GBP per hour, or when verified monetary allowances are added.

2. TIMESTAMPS & BREAKS
- Gross Shift Span: Computed from each verified clock-in to clock-out interval (15 minutes = 0.25 hours; 30 minutes = 0.50 hours; 45 minutes = 0.75 hours). An adjustment to a recorded punch requires a signed amendment record.
- Net Payable Hours: Payable hours = gross shift span minus verified unpaid break time.
- Unpaid break time is deducted where an unpaid break is recorded on the attendance log, designated as unpaid in the written policy, or triggered by an explicit contractual threshold. Breaks designated as paid remain within payable hours.

3. RATES, SUPPLEMENTS, PRO-RATA & CARRYOVERS
- Multi-Rate Decomposition: Base hours, overtime premium tiers above a contractual threshold, night or unsocial-hours premiums, holiday or bank-holiday multipliers, and role or skill supplements are partitioned into disjoint buckets before each bucket is multiplied by its own rate.
- Pro-Rata: A pro-rata amount applies the calculation basis specified in the contract.
- Holiday Pay Reference Periods: Where a contract or policy specifies an averaging reference period, holiday pay applies the average over that specified period.
- Carryover & Retroactive Deltas: Amounts carried across periods reconcile as verified entitlement minus amount previously paid. Proven duplicate punches or transcription errors are removed using primary line items.
[/REFERENCE CORPUS]""",

    "PHY": """[REFERENCE CORPUS: PHYSICAL CONSERVATION LAWS, MECHANICS & HARDWARE BUDGETS]
PRECEDENCE: Conservation laws, kinematic constraints, constitutive material limits, and formal interface specifications govern physical conclusions.

1. CLASSICAL MECHANICS, FLUIDS & GASES
- Hydrostatic Pressure: Gauge pressure at depth h below the free surface of a static fluid of density rho is P = rho * g * h.
- Buoyancy (Archimedes): A floating body displaces a volume of fluid whose weight equals the body's own weight. A body fully submerged and resting on the bottom displaces a volume of fluid equal to its own volume.
- Springs (Sibling Rules): In series, 1/k_eff = 1/k1 + 1/k2. In parallel, k_eff = k1 + k2. Extension x = F / k_eff.
- Resistors (Sibling Rules): In series, R_total = R1 + R2. In parallel, 1/R_total = 1/R1 + 1/R2. Ohm's law: I = V / R.
- Ideal Gas Processes (Sibling Regimes): Isothermal: P1 * V1 = P2 * V2. Adiabatic: P * V^gamma = constant. Isobaric: V1 / T1 = V2 / T2.
- Newton's Second Law with Friction: F_net = m * a. With a constant kinetic friction force F_k opposing motion, the applied force is F_applied = m * a + F_k.
- Fluid Continuity: For incompressible steady flow, volumetric flow rate Q = A * v is conserved, so A1 * v1 = A2 * v2. Mass flow m_dot = rho * A * v.

2. THERMODYNAMICS & SILICON THERMAL FLUX
- Sensible Heat: Q = m * c * dT (no phase change).
- Calorimetric Mixing (no phase change, isolated system): m1*c1*(T_final - T1) + m2*c2*(T_final - T2) = 0. With c1 = c2, T_final = (m1*T1 + m2*T2) / (m1 + m2).
- Steady Conduction: Tj = T_base + P_diss * R_theta.
- Local Heat Flux: q'' = P_local / A_local. Package-average temperature does not bound local junction temperature. Example reference-design envelope: q'' <= 1.5 W/mm^2 and Tj <= 105 degC (actual limits are design-specific).

3. SOLID MECHANICS & MATERIAL REGIMES
- Kinematic Contact: Across a positive free-air clearance, contact force is zero.
- Plastic Deformation: Permanent deformation or buckling of a structural member requires load exceeding its yield or critical buckling threshold, and the deformation is geometrically continuous with adjoining attached parts.
- Brittle vs. Ductile (Sibling Regimes): Ductile metals yield plastically after a small elastic range. Rigid amorphous and thermoset polymers such as PMMA have low fracture strain (about 1-3%) and fail by crazing, stress-whitening, or brittle fracture.

4. HIGH-SPEED INTERCONNECT BUDGETS
- PCIe 6.0 (64 GT/s PAM4, 16 GHz Nyquist): Reference end-to-end channel insertion loss budget of 32 dB at 16 GHz across package, PCB routing, vias, connectors, and passive cables or risers.
- Passive vs. Active (Sibling Rule): Insertion losses in dB add across passive series segments. A protocol-aware active retimer divides the channel into two separately budgeted link segments.
[/REFERENCE CORPUS]""",
}


def get_corpus_for_sample(sample_id: str) -> str:
    """Return the static domain packet for a sample id such as 'STA-02'."""
    prefix = str(sample_id).strip().split("-")[0].upper()
    if prefix not in DOMAIN_CORPUS:
        raise KeyError(f"Unknown domain prefix {prefix!r} for sample_id={sample_id!r}")
    return DOMAIN_CORPUS[prefix]
