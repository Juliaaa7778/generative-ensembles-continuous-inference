# Validation performed for this release

The checks below were run during consolidation on15 November2026. Full production training was not run.

* All nine figures rendered on CPU from the repository data, with bootstrap consistency assertions and automatic detection of text outside the fixed canvas. The main axes boxes were checked for equal physical dimensions within each layout class and alignment across rows/columns.
* The tracked-file export was rendered from an independent directory, without the old source trees or SSH access. This checks that plotting inputs are actually included in the public-size package.
* The revised18-page manuscript compiled with LaTeX. All nine figure placements were rendered for visual inspection. A source comparison verified that only includegraphics sizing, figure environments and the intervening float spacing changed; prose and captions were unchanged.
* PDF page boxes and embedded STIX font names were checked. Heatmap cells in Figs.3,4,8 are embedded at600dpi to prevent PDF polygon-stitching artifacts; axes, type, curves and contours remain vector elements. This does not interpolate or smooth the data.
* Kac–Ward references for L16,32,64 were recomputed. On a3×3 lattice, the deterministic derivatives were compared against full enumeration and the library's analytic result. At each plotted temperature, h=0.0001 and2h were compared. Maximum discrepancy in Cv/N:1.33e-7. Details: `data/references/kacward_validation.json`.
* All three C++17 bootstrap libraries compiled on Linux. On the actual recovered2D/3D pools, native MH dwell counts exactly matched the Python implementation; ESS absolute differences were3.75e-16 and1.50e-15.
* WPE's existing28 unit tests passed on CPU, including a tiny training test. Its actual warm-region cache also passed energy, MH-chain, source-allocation and adaptive-denominator validation.
* FA's actual seed2026101211 pool completed all81 targets plus one full bootstrap replicate. Both the main array and the first replicate were compared to the archived arrays. Native statistics were also compared to the Python implementation at three fields.
* The40 scientific recipe stages passed dry-run entry-point checks. Their CLI flags were checked against argparse definitions. All28 original CLI entry points exposing help imported and returned help successfully on the server. The new zero-field/alpha wrappers were also checked. These checks do not establish completion of multi-hour GPU jobs.
* All288 Python source files present at the syntax-check checkpoint parsed successfully. No credentials were found by the publication-preparation scan of source/config files.

Machine-readable evidence lives in `provenance/{recipe_checks,cli_checks,kernel_validation,fa_smoke_validation,pdf_fonts,syntax_check,server_environment}.json`. The `data_sha256.json` manifest protects the frozen numerical inputs. `figures/sha256.json` identifies the delivered PDF files; PDF metadata timestamps can change their hashes on re-render without changing the plotted results.

Known historical gaps and reproduction-level boundaries are listed in the README. They are not silently filled with new experiments or fabricated provenance.
